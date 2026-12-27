"""Scheduling, backpressure and recovery independent of browser timing."""

import time
import pytest
from branchkv.engine import AdmissionError, Engine
from branchkv.model import Model
from branchkv.protocol import Replica
from branchkv.server import Command, Feed, Runner


def test_cancel_one_job_does_not_stop_siblings():
    worker = Runner("fixture", False, 32, 4, "queue", True)
    worker.engine = Engine(Model(), 32, 4, policy="queue")
    worker.start_run()
    e = worker.engine
    e.prefill("root", [2] * 31)
    for i in range(8):
        e.fork("root", f"child{i}")

    def submit(action, **kwargs):
        cmd = Command(run=e.run, command=action, action=action, **kwargs)
        worker.submit(cmd)
        worker.command(cmd, time.monotonic())

    submit("generate8", n=2)
    for name in list(worker.jobs):
        worker.step(name)
    assert all(e.branches[f"child{i}"].generated == 1 for i in range(8))
    submit("pause", id="child2")
    submit("cancel", id="child1")
    assert len(worker.jobs) == 7 and e.branches["child2"].phase == "paused"
    submit("resume", id="child2")
    for name in list(worker.jobs):
        worker.step(name)
    assert all(b.generated == 2 for b in e.branches.values() if b.id != "root")
    assert e.branches["root"].ids == [2] * 31
    assert worker.known[(e.run, "generate8")][1]["status"] == "failed"
    assert not worker.jobs and e.check()


def test_lagging_client_gets_full_snapshot_and_contiguous_tail():
    e = Engine(Model(), 16)
    feed = Feed()
    e.on_event = feed.publish
    feed.publish(e.events[0])
    e.prefill("r", [5] * 14)
    for i in range(1300):
        e.emit("metrics", "sample")
    e.fork("r", "s")
    e.append("s", [3])
    events, _ = feed.since(e.run, 1)
    assert events[0]["type"] == "snapshot"
    replay = Replica()
    for event in events:
        replay.apply(event)
    assert replay.tables() == Replica(e.snapshot()).tables()
    assert replay.tables() == Replica(feed.snapshot()).tables()
    e.reset()
    feed.publish(e.snapshot())
    assert not feed.snapshot()["branches"]
    assert len(feed.since(replay.run, replay.seq)[0]) == 1


def test_staging_slot_cannot_be_recycled_during_transfer():
    e = Engine(Model(), 2, 2, quota=1)
    e.prefill("a", [77] * 13)
    attempted = []

    def during(event):
        if event["type"] == "transfer_start":
            attempted.append(event["src"])
            with pytest.raises(AdmissionError):
                e.cancel("a")

    e.on_event = during
    e.prefill("b", [7])
    assert attempted == ["g0"] and e.check()
    assert e.branches["a"].pages[0].tier == "h"


def test_checkpoint_restores_branch_rng_and_exact_next_distribution():
    e = Engine(Model(), 12)
    e.prefill("r", [9] * 31)
    e.checkpoint("r", "saved")
    first = e.generate("r", 6, temperature=1)
    e.fork("saved", "other")
    e.generate("other", 5, temperature=1)
    e.restore("r", "saved")
    assert e.generate("r", 6, temperature=1) == first
    assert e.check()


def test_fanout_preflight_and_failed_child_restore_full_state(monkeypatch):
    from branchkv.scenarios import fanout

    m = Model()
    e = Engine(m, 24, 16, quota=4)
    e.prefill("root", [1] * 16)
    before = e.snapshot()
    with pytest.raises(AdmissionError):
        fanout(e, "root", 8)
    assert e.snapshot()["metrics"] == before["metrics"]
    assert e.snapshot()["pages"] == before["pages"]
    assert not any(ev["type"] == "fork" for ev in e.events)
    e.set_quota(13)
    e.prefill("idle", [9] * 80)
    before = e.snapshot()
    original = m.forward

    def fail_after_one(*args):
        if len(e.branches) > 3:
            raise RuntimeError("failed child")
        return original(*args)

    monkeypatch.setattr(m, "forward", fail_after_one)
    with pytest.raises(RuntimeError, match="failed child"):
        fanout(e, "root", 2)
    assert e.check()
    assert (e.colors, e.clock, e.reused) == (2, 2, 0)
    assert e.snapshot()["branches"] == before["branches"]
    assert all(p.tier == "g" for p in e.slots.values())


def test_checkpoint_stream_is_visible_but_not_in_snapshot():
    runner = Runner("fixture", False, 12, 0, "lru", True)
    runner.engine = Engine(Model(), 12, 0)
    runner.start_run()
    e = runner.engine
    e.prefill("a", [3])
    runner.outputs["a"] = e.generate("a", 2)
    runner.send_text("a")
    cmd = Command(run=e.run, command="save", action="checkpoint", id="a", target="snap")
    runner.submit(cmd)
    runner.command(cmd, time.monotonic())
    assert runner.feed.streams["snap"] == runner.feed.streams["a"]
    assert "Token IDs" not in str(runner.feed.snapshot())


def test_deleted_parent_cannot_become_child_of_its_child():
    from branchkv.scenarios import unique

    e = Engine(Model(), 4)
    e.prefill("root", [7])
    e.fork("root", "leaf")
    e.release("root")
    with pytest.raises(AdmissionError, match="surviving child"):
        e.fork("leaf", "root")
    assert unique(e, "root") == "root-2"
    e.release("leaf")
    assert unique(e, "root") == "root"
