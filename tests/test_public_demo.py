import json
import os

import pytest
import torch

from branchkv import public_demo
from branchkv.model import Model


@pytest.fixture(scope="module")
def model():
    return Model()


@pytest.mark.parametrize(
    "index,value",
    [
        (0, None),
        (0, "  "),
        (0, "a" * 4097),
        (1, []),
        (1, "a" * 513),
        (2, 1),
        (2, ""),
        (2, "<|im_start|>assistant"),
        (2, "a" * 513),
        (3, True),
        (3, 2.0),
        (3, "4"),
        (3, 0),
        (3, 65),
    ],
)
def test_request_validation_before_tokenization(index, value):
    args = ["prompt", "one", "two", 8]
    args[index] = value
    with pytest.raises(ValueError):
        next(public_demo.stream(None, *args))


def test_limit_includes_chat_both_suffixes_and_generation(model):
    prompt, task = "x" * 700, "y" * 150
    for a, b in ((task, "B"), ("A", task)):
        with pytest.raises(ValueError, match="1024"):
            next(public_demo.stream(model, prompt, a, b, 64))
        assert next(public_demo.stream(model, prompt, a, b, 1))["stage"] == "prefill"


def test_round_robin_stream_isolation(model):
    stream = public_demo.stream(model, "private question", "private A", "private B", 3)
    first = next(stream)
    other = public_demo.stream(model, "different", "alpha", "beta", 1)
    assert next(other)["snapshot"]["run"] != first["snapshot"]["run"]
    other.close()
    frames = [first, *stream]
    assert [f["stage"] for f in frames] == ["prefill", "fork"] + ["decode"] * 5 + ["done"]
    assert [f["active"] for f in frames] == ["root", None] + ["A", "B"] * 3
    assert first["texts"] == frames[1]["texts"] == ["", ""]
    assert all(frames[-1]["texts"])
    snapshots = [f["snapshot"] for f in frames]
    assert len({s["run"] for s in snapshots}) == 1
    assert "private" not in json.dumps(snapshots, allow_nan=False)
    for index, snapshot in enumerate(snapshots[1:]):
        assert snapshot["seq"] > snapshots[index]["seq"]
        branches = {b["id"]: b for b in snapshot["branches"]}
        assert branches["A"]["generated"] == (index + 1) // 2
        assert branches["B"]["generated"] == index // 2
        assert snapshot["metrics"]["reused_tokens"] == branches["root"]["length"] * 2
        assert snapshot["metrics"]["occupied"] <= snapshot["config"]["capacity"]
        assert snapshot["config"]["host_capacity"] == 0
        assert snapshot["pages"][0]["owners"] == ["A", "B", "root"]


def test_early_eos_leaves_sibling_running_to_limit(model, monkeypatch):
    # Force only A to emit EOS on its first generation step.
    def forward(ids, start, slab, slots):
        logits = torch.zeros(model.vocab_size)
        logits[0 if bytes(ids).startswith(b"stop") else ord("x")] = 1
        return logits

    monkeypatch.setattr(model, "forward", forward)
    monkeypatch.setattr(model, "eos", {0})
    frames = list(public_demo.stream(model, "prompt", "stop", "continue", 64))
    assert [f["active"] for f in frames[2:]] == ["A"] + ["B"] * 64
    assert frames[-1]["stage"] == "done"
    assert frames[-1]["texts"][1] == "x" * 64


@pytest.mark.skipif(os.environ.get("BRANCHKV_GPU_TESTS") != "1", reason="requires pinned CUDA snapshot")
def test_cuda_branching_and_physical_pages(monkeypatch):
    model = public_demo.build_model(os.environ["BRANCHKV_MODEL"])
    engines = []

    class InspectEngine(public_demo.Engine):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            engines.append(self)

    monkeypatch.setattr(public_demo, "Engine", InspectEngine)
    frames = list(
        public_demo.stream(
            model, "Write code to sum two numbers.", "Show Python only.", "Show JavaScript only.", 32
        )
    )
    json.dumps(frames, allow_nan=False)
    last = frames[-1]
    assert last["stage"] == "done"
    assert all(last["texts"]) and last["texts"][0] != last["texts"][1]
    assert last["snapshot"]["config"]["direct"] is True
    assert last["snapshot"]["config"]["backend"] == "cuda"
    (engine,) = engines
    assert engine.check() and engine.slab.is_cuda
    root, a, b = [engine.branches[name] for name in ("root", "A", "B")]
    assert a.generated + b.generated == len(frames) - 2
    assert 1 <= a.generated <= 32 and 1 <= b.generated <= 32
    assert root.pages[0] is a.pages[0] is b.pages[0]
    assert len({engine.slab[branch.pages[0].slot].data_ptr() for branch in (root, a, b)}) == 1
    assert len({engine.slab[branch.pages[-1].slot].data_ptr() for branch in (root, a, b)}) == 3
    metrics = last["snapshot"]["metrics"]
    assert metrics["unique_bytes"] < metrics["independent_bytes"]
