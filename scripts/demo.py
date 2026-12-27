"""Regenerate browser data and cross-client table checkpoints from the real fixture."""

from pathlib import Path
import json

from branchkv.engine import Engine
from branchkv.model import Model
from branchkv.protocol import Replica, export_trace
from branchkv.scenarios import initial, preset


def main():
    m = Model()
    e = Engine(m)
    preset(e, "Copy on write")
    e.checkpoint("right", "after")
    for name in list(e.branches):
        e.release(name)
    preset(e, "Memory pressure")
    for name in list(e.branches):
        e.release(name)
    e.set_quota(e.capacity)
    initial(e)
    e.checkpoint("root", "origin")
    e.generate("tests", 8)
    e.release("origin")
    e.emit("run_end", "Recorded fixture complete")
    e.check()
    Path("web/public").mkdir(parents=True, exist_ok=True)
    demo = export_trace(e.events)
    Path("web/public/demo.jsonl").write_text(demo, encoding="utf8")
    Path("artifacts/demo.jsonl").write_text(demo, encoding="utf8")
    canonical = []
    replica = Replica()
    for event in e.events:
        replica.apply(event)
        if event["type"] in {"checkpoint", "run_end"}:
            canonical.append(replica.tables())
    assert canonical[-1] == Replica(e.snapshot()).tables()
    Path("tests/canonical.json").write_text(json.dumps(canonical, separators=(",", ":")), encoding="utf8")
    e = Engine(m, capacity=4224, host_capacity=128)
    initial(e, 8192, 8)
    for i in range(100):
        e.generate(("tests", "docs", "types", "review")[i % 4], 1)
    e.check()
    Path("artifacts/ui").mkdir(parents=True, exist_ok=True)
    Path("artifacts/ui/frames.jsonl").write_text(export_trace(e.events), encoding="utf8")
    print(f"Captured {len(e.events)} frames for {e.capacity + e.host_capacity} slots")


if __name__ == "__main__":
    main()
