import json
from pathlib import Path

import jsonschema
import pytest

from branchkv.engine import Engine
from branchkv.model import Model
from branchkv.protocol import Replica, Gap, export_trace
from branchkv.scenarios import preset


@pytest.fixture(scope="module")
def fixture():
    return Model()


def test_trace(fixture):
    engine = Engine(fixture, 32, 8)
    preset(engine, "Copy on write")
    replica = Replica()
    validate = jsonschema.Draft7Validator(json.loads(Path("schemas/event.json").read_text())).validate
    for event in engine.events:
        validate(event)
        replica.apply(event)
        replica.apply(event)
    assert replica.tables() == Replica(engine.snapshot()).tables()
    assert sum(e["type"] == "copy" for e in engine.events) == 2
    assert len({b.pages[1].key for b in engine.branches.values()}) == 3
    with pytest.raises(Gap):
        replica.apply(dict(engine.events[-1], seq=engine.seq + 2))
    with pytest.raises(Gap):
        replica.apply(dict(engine.events[-1], run="stale", seq=engine.seq + 1))
    rec = engine.snapshot()["pages"][0]
    with pytest.raises(Gap):
        replica.apply(dict(engine.events[-1], pages=[dict(rec, gen=0)], seq=engine.seq + 1))
    assert "secret" not in export_trace([dict(engine.events[0], text="secret")])


@pytest.mark.parametrize(
    "name", ["Shared prefix", "Copy on write", "Memory pressure", "Bad prediction", "Independent vs shared"]
)
def test_presets(fixture, name):
    e = Engine(fixture, 1024)
    preset(e, name)
    e.check()
    assert len(e.branches) >= 2
    if name in ("Memory pressure", "Bad prediction"):
        assert e.metrics()["restore_bytes"] > 0
    replica = Replica()
    for event in e.events:
        replica.apply(event)
    assert replica.tables() == Replica(e.snapshot()).tables()
