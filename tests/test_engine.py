import pytest
import torch
from hypothesis import given, settings, strategies as st

from branchkv.engine import Engine, AdmissionError


class TokenModel:
    """Independent oracle writes the token position into every layer."""

    device, dtype = torch.device("cpu"), torch.float32
    layers, kv_heads, head_dim = 2, 1, 1
    vocab_size, max_length, bytes_per_token = 256, 512, 16
    name, revision, direct, eos, memory = "tiny", "r1", False, set(), {}
    fail = False

    def forward(self, ids, start, slab, slots):
        for pos, token in enumerate(ids, start):
            slab[slots[pos // 16], :, :, pos % 16] = token
            if self.fail:
                raise RuntimeError("interrupted")
        return torch.arange(256, dtype=torch.float)


def assert_state(e, expected):
    e.check()
    assert set(e.branches) == set(expected)
    for name, tokens in expected.items():
        branch = e.branches[name]
        assert branch.ids == tokens
        for i, p in enumerate(branch.pages):
            storage = e.slab if p.tier == "g" else e.host
            expected_page = torch.tensor(tokens[i * 16 : i * 16 + 16])
            assert p.valid == len(expected_page)
            assert torch.all(storage[p.slot, :, :, : p.valid, 0, 0] == expected_page)


@pytest.mark.parametrize("n", [0, 1, 15, 16, 17, 31, 32, 33])
def test_forks_and_restore(n):
    e = Engine(TokenModel(), 16)
    root = list(range(n))
    e.prefill("a", root)
    e.checkpoint("a", "saved")
    e.fork("saved", "b")
    e.fork("b", "c")
    e.release("a")
    e.append("b", [200, 201])
    e.append("c", [202])
    assert_state(e, {"saved": root, "b": root + [200, 201], "c": root + [202]})
    e.restore("b", "saved")
    assert_state(e, {"saved": root, "b": root, "c": root + [202]})
    for name in ["b", "c", "saved"]:
        e.cancel(name)
        e.cancel(name)
    assert e.metrics()["occupied"] == 0


def test_reservation_and_failure_are_atomic():
    m = TokenModel()
    e = Engine(m, 3, 0)
    e.prefill("a", [1] * 31)
    e.fork("a", "b")
    with pytest.raises(AdmissionError):
        e.append("b", [7, 8])
    with pytest.raises(ValueError):
        e.fork("b", "a")
    with pytest.raises(ValueError):
        e.append("d", [7])
    m.fail = True
    with pytest.raises(RuntimeError, match="interrupted"):
        e.append("b", [9])
    assert_state(e, {"a": [1] * 31, "b": [1] * 31})
    assert e.metrics()["occupied"] == 2
    m.fail = False
    e.append("b", [9])
    assert_state(e, {"a": [1] * 31, "b": [1] * 31 + [9]})


def test_host_pressure_pins_and_generation():
    e = Engine(TokenModel(), 4, 2, quota=2)
    e.prefill("a", [1] * 17)
    p = e.branches["a"].pages[0]
    old = p.key, p.gen
    e.prefill("b", [2] * 16)
    assert not e.current(*old)
    e.append("a", [3])
    assert e.metrics()["transfer_bytes"] >= 3 * 256
    assert_state(e, {"a": [1] * 17 + [3], "b": [2] * 16})
    with pytest.raises(AdmissionError):
        e.append("a", [4] * 16)
    assert_state(e, {"a": [1] * 17 + [3], "b": [2] * 16})
    before = e.snapshot()["pages"]
    e.model.fail = True
    with pytest.raises(RuntimeError, match="interrupted"):
        e.append("b", [2])
    assert_state(e, {"a": [1] * 17 + [3], "b": [2] * 16})
    assert [(p["key"], p["owners"]) for p in before if p["valid"]] == [
        (p["key"], p["owners"]) for p in e.snapshot()["pages"] if p["valid"]
    ]


@given(
    st.lists(st.tuples(st.integers(0, 4), st.integers(0, 6), st.integers(1, 33)), min_size=10, max_size=60)
)
@settings(max_examples=60, deadline=None, derandomize=True)
def test_random_ownership(steps):
    e = Engine(TokenModel(), 9, host_capacity=5)
    history = {}
    for op, index, n in steps:
        name = f"b{index}"
        peer = f"b{(index + 1) % 7}"
        try:
            if name not in history:
                if peer in history:
                    e.fork(peer, name)
                    history[name] = history[peer].copy()
                else:
                    e.prefill(name, [index] * n)
                    history[name] = [index] * n
            elif op < 3:
                e.append(name, [n] * n)
                history[name].extend([n] * n)
            else:
                e.release(name)
                del history[name]
        except AdmissionError:
            pass
        assert_state(e, history)
    for name in history:
        e.release(name)
    assert e.metrics()["occupied"] == 0
