import csv
import json
from unittest import TestCase

from branchkv import benchmark


class AccountingTests(TestCase):
    def test_payload_is_counted_per_kv_head_without_retained_root(self):
        case = benchmark.ideal_payload(8192, 8, 512, layers=28, kv_heads=2, head_dim=128, element_size=2)
        self.assertEqual(case["bytes_per_token"], 28672)
        self.assertEqual(case["private_pages"], 4352)
        self.assertEqual(case["shared_pages"], 768)
        self.assertEqual(case["private_bytes"], 1904 * 2**20)
        self.assertEqual(case["shared_bytes"], 336 * 2**20)

    def test_only_full_prefix_pages_survive_divergence(self):
        case = benchmark.ideal_payload(31, 2, 2, layers=1, kv_heads=1, head_dim=1, element_size=4)
        self.assertEqual(case["private_pages"], 6)
        self.assertEqual(case["shared_pages"], 5)
        self.assertEqual(case["shared_bytes"], (16 + 17 * 2) * 8)
        shared = benchmark.ideal_payload(31, 2, 0, layers=1, kv_heads=1, head_dim=1, element_size=4)
        self.assertEqual(shared["shared_pages"], 2)
        self.assertEqual(shared["shared_bytes"], 31 * 8)


def test_smoke_records_reference_and_round_trip(tmp_path):
    report = benchmark.run("smoke", "fixture", tmp_path)
    data = json.loads(report.with_suffix(".json").read_text())
    assert data["backend"] == "fixture"
    assert data["status"] == "ok"
    assert data["skipped"]  # CPU doesn't exercise Triton
    rows = data["rows"]
    assert rows[0]["path"] == "gather"
    assert rows[0]["restored_bytes"] > 0
    assert rows[0]["released_pages_left"] == 0
    assert rows[0]["greedy_expected"] == rows[0]["greedy_actual"]
    assert len(rows[0]["positions"]) >= 4
    for pos in rows[0]["positions"]:
        assert pos["finite"] and pos["within_tolerance"]
        assert len(pos["dense_top2"]) == 2
        assert pos["dense_margin"] >= 0
    assert report.stat().st_size
    with report.with_suffix(".csv").open() as fp:
        assert len(list(csv.DictReader(fp))) == len(rows)
    events = [json.loads(line) for line in report.with_suffix(".jsonl").read_text().splitlines()]
    assert events[0]["type"] == "snapshot"
    assert events[-1]["metrics"]["occupied"] == 0
    assert any(event.get("src", "").startswith("h") for event in events if event.get("src"))
    assert all("text" not in event and "ids" not in event for event in events)


def test_shared_and_independent_store_the_same_ids_and_private_tail():
    from branchkv.model import Model
    from branchkv.engine import Engine
    from branchkv.workloads import sharing

    model = Model()
    for common, shared, pages, valid in [
        (True, True, 5, 50),
        (True, False, 6, 66),
        (False, True, 6, 66),
        (False, False, 6, 66),
    ]:
        engine = Engine(model, 6)
        row = sharing(engine, root=31, branches=2, suffix=2, common=common, shared=shared)
        assert row["occupied"] == pages
        assert row["unique_bytes"] == valid * model.bytes_per_token
        assert row["independent_bytes"] == 66 * model.bytes_per_token
        assert row["released_pages_left"] == 0
        assert row["reused_tokens"] == (31 if common and shared else 0)
        if shared:
            digest = row["tokens_sha256"]
        else:
            assert digest == row["tokens_sha256"]


def test_quota_and_hint_changes_preserve_the_arrivals_and_tokens():
    from branchkv.model import Model
    from branchkv.engine import Engine
    from branchkv.workloads import pressure

    model = Model()
    histories = set()
    for policy, hints, quota in [
        ("lru", "missing", 10),
        ("lru", "missing", 4),
        ("queue", "missing", 4),
        ("hint", "correct", 6),
        ("hint", "wrong", 6),
        ("hint", "stale", 6),
        ("hint", "tied", 6),
    ]:
        engine = Engine(model, 10, quota=quota, policy=policy)
        row = pressure(engine, hints=hints, first="x")
        assert row["cancellations"] >= 1
        assert row["released_pages_left"] == 0
        assert row["transfer_bytes"] == row["spill_bytes"] + row["restore_bytes"]
        assert (row["transfer_bytes"] == 0) == (quota == 10)
        assert row["ttft_ms"] > 0
        assert row["emitted_tokens"] == 2
        histories.add(row["tokens_sha256"])
    assert len(histories) == 1


def test_viewer_modes_have_identical_work_and_distinct_event_counts():
    from branchkv.model import Model
    from branchkv.engine import Engine

    model = Model()
    off, on = [benchmark.viewer_workload(Engine(model, telemetry=enabled)) for enabled in [False, True]]
    assert off["tokens_sha256"] == on["tokens_sha256"]
    assert off["event_count"] == 0 < on["event_count"]
    for row in [off, on]:
        assert row["emitted_tokens"] == 32
        assert row["ttft_ms"] >= row["queue_ms"] >= 0
        assert row["aggregate_tokens_s"] > 0
        assert row["released_pages_left"] == 0
        assert row["cuda_ms"] is None


def test_matrix_reports_every_unrun_size_and_pairs_controls():
    from itertools import product

    cases, skips = benchmark.matrix("sharing", "fixture")
    sizes = set(product((512, 2048, 8192), (1, 2, 4, 8), (64, 128, 512)))
    tested = {(c["root"], c["branches"], c["suffix"]) for c in cases}
    omitted = {(c["root"], c["branches"], c["suffix"]) for c in skips if c["reason"]}
    assert omitted == sizes - tested
    assert (8192, 8, 512) in tested
    for c in cases:
        assert dict(c, shared=not c["shared"]) in cases


def test_invalid_suite_must_not_silently_run_fixture(tmp_path):
    import pytest

    with pytest.raises(ValueError):
        benchmark.run("typo", "fixture", tmp_path)
    assert not list(tmp_path.iterdir())


def test_results_include_failing_case_and_do_not_skip_subsequent_control(tmp_path):
    from branchkv.model import Model

    model = Model()
    cases = [
        {"root": model.max_length + 1, "steps": 1, "path": "gather"},
        {"root": 31, "steps": 1, "path": "gather"},
    ]
    data = benchmark._metadata(model, "smoke", "fixture", cases, [])
    benchmark._execute(model, tmp_path, data)
    assert data["status"] == "failed"
    assert "ValueError" in data["rows"][0]["error"]
    assert data["rows"][1]["status"] == "ok"


def test_kernel_fixture_does_not_launch_cuda(tmp_path):
    report = benchmark.run("kernel", "fixture", tmp_path)
    data = json.loads(report.with_suffix(".json").read_text())
    assert data["status"] == "skipped"
    assert data["backend"] == "fixture"
    assert data["reason"]
