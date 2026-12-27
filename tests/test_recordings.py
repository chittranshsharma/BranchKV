"""Cross-check the published measurements using only public, redacted events."""

import json
from collections import defaultdict
from pathlib import Path

import jsonschema
import pytest

from branchkv.protocol import Replica

SCHEMA = jsonschema.Draft7Validator(json.loads(Path("schemas/event.json").read_text(encoding="utf8")))


@pytest.mark.parametrize("trace", sorted(Path("artifacts").rglob("*.jsonl")), ids=str)
def test_every_recorded_page_has_exactly_its_declared_owners(trace):
    state = Replica()
    for line in trace.read_text(encoding="utf8").splitlines():
        event = json.loads(line)
        SCHEMA.validate(event)
        state.apply(event)
        size = state.config["page_size"]
        token_bytes = state.config["bytes_per_token"]
        owners = defaultdict(set)
        independent = 0
        for branch in state.branches.values():
            length = branch["length"]
            if branch["phase"] != "checkpoint":
                independent += length
            assert len(branch["pages"]) == (length + size - 1) // size
            for index, key in enumerate(branch["pages"]):
                page = state.pages[key]
                assert page["start"] == index * size
                assert page["valid"] == min(size, length - index * size)
                owners[key].add(branch["id"])
        # A pending transfer can include an empty, reserved destination.
        valid = {key: p for key, p in state.pages.items() if p["valid"]}
        assert valid.keys() == owners.keys()
        assert all(sorted(owners[key]) == p["owners"] for key, p in valid.items())
        assert state.metrics["occupied"] == len(valid)
        assert state.metrics["unique_bytes"] == sum(p["valid"] for p in valid.values()) * token_bytes
        assert state.metrics["independent_bytes"] == independent * token_bytes
    assert state.run is not None


def test_browser_recordings_match_published_evidence():
    assert Path("web/public/demo.jsonl").read_bytes() == Path("artifacts/demo.jsonl").read_bytes()
    summary = json.loads(Path("artifacts/live-cuda.json").read_text(encoding="utf8"))
    replica = Replica()
    for line in Path("artifacts/live-cuda.jsonl").read_text(encoding="utf8").splitlines():
        replica.apply(json.loads(line))
    assert replica.config == summary["config"]
    assert replica.metrics == summary["metrics"]
    assert len(replica.branches) == 9
    assert {k: b["generated"] for k, b in replica.branches.items()} == summary["generated"]
    assert sum(len(p["owners"]) == 9 for p in replica.pages.values()) == summary["shared_root_pages"] == 512
