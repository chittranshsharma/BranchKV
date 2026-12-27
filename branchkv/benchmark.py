"""Reproducible local benchmarks. No fixture path downloads a model."""

import csv
import hashlib
import json
import platform
import re
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import median

import torch

from .protocol import export_trace
from .workloads import SEED, TOLERANCES, correctness, pressure, sharing, viewer_workload

PAGE = 16


def ideal_payload(root, branches, suffix, *, layers, kv_heads, head_dim, element_size):
    """Logical KV payload, including copied tails and excluding a retained parent."""
    bpt = 2 * layers * kv_heads * head_dim * element_size
    common = root - root % PAGE if suffix else root
    private = (root + suffix) * branches
    shared = private - (branches - 1) * common
    private_pages = branches * ((root + suffix + PAGE - 1) // PAGE)
    return {
        "bytes_per_token": bpt,
        "private_pages": private_pages,
        "shared_pages": private_pages - (branches - 1) * ((common + PAGE - 1) // PAGE),
        "private_bytes": private * bpt,
        "shared_bytes": shared * bpt,
    }


def matrix(suite, backend):
    cases, skips = [], []
    if suite in ("smoke", "correctness"):
        paths = ["gather"]
        if backend == "cuda":
            paths.append("triton")
        else:
            skips.append({"path": "triton", "reason": "The CPU fixture cannot exercise CUDA kernels."})
        for path, root in product(paths, [31] if suite == "smoke" else [31, 257]):
            cases.append(dict(root=root, steps=2 if suite == "smoke" else 4, path=path))
    elif suite == "sharing":
        shapes = [
            (512, 1, 64, True),
            (512, 4, 64, True),
            (511, 4, 64, True),
            (512, 4, 0, True),
            (512, 4, 64, False),
            (2048, 4, 128, True),
            (8192, 8, 512, True),
        ]
        for r, b, s, common in shapes:
            for shared in [False, True]:
                cases.append(dict(root=r, branches=b, suffix=s, common=common, shared=shared))
        for r, b, s in product([512, 2048, 8192], [1, 2, 4, 8], [64, 128, 512]):
            if (r, b, s, True) not in shapes:
                skips.append(
                    dict(
                        root=r,
                        branches=b,
                        suffix=s,
                        reason="Bounded local sweep prioritizes controls and endpoint sizes.",
                    )
                )
    elif suite == "pressure":
        policies = [("lru", "missing"), ("queue", "missing")]
        policies += [("hint", h) for h in ("correct", "missing", "wrong", "stale", "tied")]
        for first, quota, (policy, hints) in product(["x", "c"], [10, 6, 4], policies):
            cases.append(dict(first=first, quota=quota, policy=policy, hints=hints))
    elif suite == "viewer":
        cases = [{"telemetry": False}, {"telemetry": True}]
        skips.append({"reason": "Live 3D needs a separate attached browser run."})
    else:
        raise ValueError(f"unknown suite {suite!r}")
    return cases, skips


def _label(suite, case):
    if suite in ("smoke", "correctness"):
        return f"{case['path']} {case['root']}"
    if suite == "viewer":
        return "telemetry on" if case["telemetry"] else "telemetry off"
    if suite == "sharing":
        prefix = "common" if case["common"] else "distinct"
        mode = "fork" if case["shared"] else "private"
        return f"{case['root']} × {case['branches']} + {case['suffix']} {prefix} {mode}"
    return f"{case['first']} q{case['quota']} {case['policy']} {case['hints']}"


def _trial(suite, model, case):
    from .engine import Engine

    if model.device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    if suite in ("smoke", "correctness"):
        model.direct = case["path"] == "triton"
        quota = (case["root"] + 15) // 16 + 2
        engine = Engine(model, capacity=2 * quota, host_capacity=quota, quota=quota)
        row = correctness(engine, root=case["root"], steps=case["steps"])
    elif suite == "sharing":
        payload = ideal_payload(
            case["root"],
            case["branches"],
            case["suffix"],
            layers=model.layers,
            kv_heads=model.kv_heads,
            head_dim=model.head_dim,
            element_size=model.dtype.itemsize,
        )
        # Identical allocation and admission rules in both arms.
        engine = Engine(model, capacity=payload["private_pages"], host_capacity=0)
        row = sharing(engine, **case)
        mode = "shared" if case["common"] and case["shared"] else "private"
        row["matches_accounting"] = (
            row["occupied"] == payload[mode + "_pages"] and row["unique_bytes"] == payload[mode + "_bytes"]
        )
    elif suite == "pressure":
        engine = Engine(model, capacity=10, host_capacity=10, quota=case["quota"], policy=case["policy"])
        row = pressure(engine, first=case["first"], hints=case["hints"])
    else:
        engine = Engine(model, telemetry=case["telemetry"])
        row = viewer_workload(engine)
    return row, list(engine.events)


def _metadata(model, suite, backend, cases, skips):
    build = hashlib.sha256()
    for file in sorted(Path(__file__).parent.glob("*.py")):
        build.update(file.name.encode())
        build.update(file.read_bytes().replace(b"\r\n", b"\n"))
    return {
        "suite": suite,
        "backend": backend,
        "build_sha256": build.hexdigest(),
        "command": f"python -m branchkv benchmark --suite {suite} --backend {backend}",
        "model": model.name,
        "revision": model.revision,
        "dtype": str(model.dtype),
        "layers": model.layers,
        "kv_heads": model.kv_heads,
        "head_dim": model.head_dim,
        "bytes_per_token": model.bytes_per_token,
        "page_size": PAGE,
        "model_memory": model.memory,
        "gpu": torch.cuda.get_device_name() if backend == "cuda" else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "transformers": version("transformers"),
        "threads": torch.get_num_threads(),
        "seed": SEED,
        "vocab_size": model.vocab_size,
        "eos": sorted(model.eos),
        "streams": (
            "Python random.Random(6413 + index). First raw ID is index. "
            "Fill to length with randrange(vocab_size), discarding EOS. No template or BOS. "
            "Common prefix and viewer use 1. Distinct prefixes start at 1 by branch. "
            "Forced suffixes start at 32 by branch. Pressure roots a..d use 1..4, "
            "x forks a, resumed suffixes use 32 and 33. Correctness filler uses 2."
        ),
        "policy": "LRU except pressure. Hint delay=1, children=1, age=0 or stale 32. FIFO queue.",
        "limits_max_mean_relative_l2": TOLERANCES[model.dtype],
        "manifest": cases,
        "skipped": skips,
        "rows": [],
        "status": "ok",
    }


def _error(exc):
    # Keep known admission details, avoid paths and model-loader output in public files.
    message = str(exc).splitlines()[0] if str(exc) else ""
    if re.search(r"[/\\]|https?:|0x[\da-fA-F]+", message):
        message = "See the local exception for details."
    return f"{type(exc).__name__} {message[:160]}"


def _write(base, data):
    raw = base.with_suffix(".json")
    raw.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    records = json.loads(raw.read_text(encoding="utf8"))
    keys = list(dict.fromkeys(k for row in records["rows"] for k in row))
    with base.with_suffix(".csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, ["backend", *keys])
        writer.writeheader()
        for row in records["rows"]:
            writer.writerow(
                {
                    "backend": records["backend"],
                    **{k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()},
                }
            )
    report = base.with_suffix(".md")
    report.write_text(_markdown(records), encoding="utf8")
    return report


def _markdown(data):
    suite, backend = data["suite"], data["backend"]
    base = f"{suite}-{backend}"
    lines = [
        f"# BranchKV · {suite} · {backend}",
        "",
        f"**{data['status']}** · {data['model']} · {data['dtype']} · {data['gpu'] or 'CPU'}",
        "",
        f"`{data['command']}`",
        "",
        f"[Manifest and samples]({base}.json) · [CSV]({base}.csv)",
    ]
    if data.get("trace"):
        lines[-1] += f" · [Trace]({base}.jsonl) ({data['trace']})"
    columns = {
        "smoke": ["max_abs", "top1_disagreements", "greedy_equal", "first_page_exact", "restored_bytes"],
        "pressure": ["spill_bytes", "restore_bytes", "wait_ms", "ttft_ms", "queue_ms", "elapsed_ms"],
        "sharing": ["occupied", "unique_bytes", "pool_bytes", "reused_tokens", "elapsed_ms"],
        "viewer": ["events_s", "ttft_ms", "decode_tokens_s", "output_tokens_s", "elapsed_ms"],
    }
    cols = columns.get(suite, columns["smoke"])
    if suite in ("smoke", "correctness"):
        lines += [
            "",
            "Max absolute error is over all teacher-forced positions. Greedy IDs are checked separately.",
        ]
    else:
        lines += [
            "",
            "Medians across measured trials. The linked files include individual samples and warm-ups.",
            "Elapsed time covers work through the last cached token, excluding release and model loading.",
        ]
    lines.extend(["", "| Case | n | " + " | ".join(cols) + " |", "|---|---:|" + "---:|" * len(cols)])
    measured = [r for r in data["rows"] if r["trial"] >= 0 and not r.get("error")]
    for name in dict.fromkeys(r["case"] for r in measured):
        group = [r for r in measured if r["case"] == name]
        values = [median(r[col] for r in group) for col in cols]
        metrics = " | ".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in values)
        lines.append(f"| {name} | {len(group)} | {metrics} |")
    if data["skipped"]:
        lines += ["", f"Excluded {len(data['skipped'])} entries. Full list in JSON."]
        lines.extend(f"- {reason}" for reason in dict.fromkeys(x["reason"] for x in data["skipped"]))
    problems = [r for r in data["rows"] if r["status"] != "ok"]
    if problems:
        lines.extend(["", "## Exceptions and discrepancies", ""])
        lines.extend(f"- {r['case']} · {r.get('error', r['status'])}" for r in problems)
    return "\n".join(lines) + "\n"


def _arm(suite, case):
    """Comparable token histories share this key, independently of paging choices."""
    if suite == "sharing":
        return tuple(case[k] for k in ("root", "branches", "suffix", "common"))
    if suite == "pressure":
        return case["first"]
    return suite


def _save_trace(suite, case):
    if suite == "pressure":
        return case["quota"] == 4 and case["hints"] == "wrong"
    if suite == "sharing":
        return case["root"] == 511 and case["shared"]
    return case.get("telemetry", True)


def _execute(model, out, data):
    suite = data["suite"]
    base = out / f"{suite}-{data['backend']}"
    histories = {}
    for case in data["manifest"]:
        timed = suite not in ("smoke", "correctness")
        start, stop = (-2, 5) if timed else (0, 1)
        for trial in range(start, stop):
            row = dict(case=_label(suite, case), **case, trial=trial, status="ok")
            data["rows"].append(row)
            try:
                values, events = _trial(suite, model, case)
                row.update(values)
                if trial == 0 and "trace" not in data and _save_trace(suite, case):
                    base.with_suffix(".jsonl").write_text(export_trace(events), encoding="utf8")
                    data["trace"] = row["case"]
                if "tokens_sha256" in row:
                    digest = row["tokens_sha256"]
                    if histories.setdefault(_arm(suite, case), digest) != digest:
                        raise AssertionError("Token histories differ between controlled runs")
                if not row.get("matches_accounting", True):
                    raise AssertionError("Measured KV page counts or payload differ from arithmetic")
                if not row.get("within_tolerance", True):
                    raise AssertionError("Logits outside predeclared tolerance")
                if row.get("top1_disagreements") or not row.get("greedy_equal", True):
                    row["status"] = "review"
                    if data["status"] == "ok":
                        data["status"] = "review"
            except Exception as exc:
                row["error"] = _error(exc)
                row["status"] = data["status"] = "failed"
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    raise
                break


def run(suite, backend, out):
    """Run a suite and return the path to a report generated from saved JSON."""
    from .model import Model

    out = Path(out)
    if backend not in ("fixture", "cuda"):
        raise ValueError(f"unknown backend {backend!r}")
    if suite == "kernel":
        if backend == "fixture":
            out.mkdir(exist_ok=True, parents=True)
            reason = "Direct paged attention needs CUDA. Run with --backend cuda on supported hardware."
            result = dict(suite=suite, backend=backend, status="skipped", reason=reason)
            (out / "kernel-fixture.json").write_text(json.dumps(result, indent=2), encoding="utf8")
            path = out / "kernel-fixture.md"
            path.write_text(f"# Kernel · skipped\n\n{reason}\n", encoding="utf8")
            return path
        from .kernel_bench import run as run_kernel

        out.mkdir(exist_ok=True, parents=True)
        result = run_kernel(out)
        if result["status"] == "failed":
            raise AssertionError("Kernel checks failed. See kernel.md")
        return out / "kernel.md"

    cases, skips = matrix(suite, backend)
    out.mkdir(exist_ok=True, parents=True)
    base = out / f"{suite}-{backend}"
    try:
        model = Model(backend)
    except Exception as exc:
        failure = {"status": "failed", "backend": backend, "suite": suite, "error": _error(exc)}
        base.with_suffix(".json").write_text(json.dumps(failure, indent=2), encoding="utf8")
        raise
    data = _metadata(model, suite, backend, cases, skips)
    try:
        with torch.inference_mode():
            _execute(model, out, data)
    finally:
        report = _write(base, data)
    if data["status"] == "failed":
        raise AssertionError(f"Benchmark failures saved in {report}")
    return report
