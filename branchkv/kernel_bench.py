"""Single-layer Qwen attention timing. Uses synthetic CUDA tensors and no model weights."""

import csv
import gzip
import hashlib
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
import torch.nn.functional as F

from .kernel import PAGE, gather_decode, gather_kv, paged_decode, triton

SEED = 839
REPS = 7
WARMUPS = 2
INNER = 8
LIMITS = {  # max absolute, mean absolute, L2(error) / L2(reference)
    torch.float16: (0.003, 0.0002, 0.002),
    torch.bfloat16: (0.03, 0.0015, 0.015),
}


def _inputs(lengths, dtype):
    batch = len(lengths)
    pages = (max(lengths) + PAGE - 1) // PAGE
    slab_bytes = batch * pages * 28 * 2 * PAGE * 2 * 128 * dtype.itemsize
    if torch.cuda.mem_get_info()[0] < slab_bytes + (4 << 30):
        raise MemoryError("requires slab plus 2 GiB workspace and 2 GiB reserve")
    rng = torch.Generator(device="cuda").manual_seed(SEED)
    table = torch.randperm(batch * pages, device="cuda", generator=rng).view(batch, pages)
    # Preserve the same stride between slots as the physical 28-layer engine slab.
    cache = torch.empty(batch * pages, 28, 2, PAGE, 2, 128, device="cuda", dtype=dtype)[:, 13]
    cache.normal_(generator=rng)
    q = torch.randn(batch, 12, 128, device="cuda", dtype=dtype, generator=rng)
    return q, cache, table, torch.tensor(lengths, device="cuda")


def _timings(fn):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    before = perf_counter_ns()
    fn()
    torch.cuda.synchronize()
    first = (perf_counter_ns() - before) / 1e6
    for _ in range(WARMUPS):
        fn()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(REPS):
        start.record()
        for _ in range(INNER):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / INNER)
    return first, samples, torch.cuda.max_memory_allocated() - baseline


def _errors(value, reference):
    err = (value.float() - reference.float()).abs()
    return err.max().item(), err.mean().item(), (err.norm() / reference.float().norm()).item()


def _profile(path, gather, direct):
    """Save Chrome trace spans only. Never serialize paths, pointers, host IDs or stacks."""
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as prof:
        for label, operation in [("gather", gather), ("direct", direct)]:
            with torch.profiler.record_function(label):
                operation()
            torch.cuda.synchronize()
    events = []
    totals = {"gather": 0.0, "direct": 0.0, "gpu": 0.0}
    for event in prof.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            name = next(
                (s for s in ("_walk", "_merge", "flash", "index", "copy") if s in event.name),
                "other CUDA",
            )
            lane = "gpu"
            category = "CUDA kernel or transfer"
        elif event.name in ("gather", "direct"):
            name = lane = event.name
            category = "CPU dispatch"
        else:
            continue
        dur = event.time_range.elapsed_us()
        totals[lane] += dur
        events.append(
            dict(
                ph="X",
                cat=category,
                name=name,
                pid=1,
                tid=2 if lane == "gpu" else 1,
                ts=event.time_range.start,
                dur=dur,
            )
        )
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump({"traceEvents": events}, f)
    return {
        "cpu_dispatch_us": {k: totals[k] for k in ("gather", "direct")},
        "gpu_cumulative_us": totals["gpu"] or None,
        "file": path.name,
    }


@torch.inference_mode()
def measure(lengths, dtype, profile_path=None):
    q, cache, table, lens = _inputs(lengths, dtype)
    end = max(lengths)
    uniform = min(lengths) == end
    mask = None if uniform else torch.arange(end, device=q.device) < lens[:, None]
    keys, values = gather_kv(cache, table, q.size(1), end)

    def attention(k, v):
        visible = None if mask is None else mask[:, None, None]
        return F.scaled_dot_product_attention(q.unsqueeze(2), k, v, attn_mask=visible).squeeze(2)

    def gather():
        if uniform:
            return attention(*gather_kv(cache, table, q.size(1), end))
        return gather_decode(q, cache, table, lens)

    def direct():
        return paged_decode(q, cache, table, lens)

    row = {"lengths": lengths, "dtype": str(dtype), "status": "ok"}
    for name, fn in (("direct", direct), ("gather", gather), ("sdpa", lambda: attention(keys, values))):
        first, samples, peak = _timings(fn)
        row[name + "_first_ms"] = first
        row[name + "_us"] = samples
        row[name + "_median_us"] = median(samples)
        row[name + "_peak_bytes"] = peak
    candidate, reference = direct(), gather()
    if not torch.isfinite(candidate).all() or not torch.isfinite(reference).all():
        raise FloatingPointError("nonfinite decode attention")
    error = _errors(candidate, reference)
    row["max_abs"], row["mean_abs"], row["relative_l2"] = error
    row["limits"] = LIMITS[dtype]
    if any(e > t for e, t in zip(error, LIMITS[dtype])):
        row["status"] = "failed"
    # Calibrate against higher precision dense SDPA for the longest individual row.
    i = lengths.index(end)
    fp32 = F.scaled_dot_product_attention(q[i, :, None].float(), keys[i].float(), values[i].float()).squeeze(
        1
    )
    row["gather_vs_fp32"] = _errors(reference[i], fp32)
    row["direct_vs_fp32"] = _errors(candidate[i], fp32)
    if profile_path:
        try:
            row["profile"] = _profile(profile_path, gather, direct)
        except (RuntimeError, AssertionError) as exc:
            row["profile"] = {"unavailable": type(exc).__name__}
    return row


def _write(out, data):
    path = out / "kernel.json"
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    raw = json.loads(path.read_text(encoding="utf-8"))
    lines = [
        "# Single-layer decode attention",
        "",
        f"Status **{raw['status']}**. {raw.get('reason', '')}",
        f"Device {raw.get('gpu', 'unavailable')}. Synthetic Qwen layout, no model generation.",
        "",
        "Medians in microseconds from CUDA events, including any gaps between launches. "
        f"Each of {REPS} samples averages {INNER} calls after first invocation and {WARMUPS} warm-ups.",
        "Gather includes staging and attention. SDPA uses already staged keys and values. "
        "Direct reads slots in place. First direct wall time in ms can include compilation or cache loading.",
        "",
        "| Type | Batch | Max tokens | Gather µs | SDPA µs | Direct µs | First direct ms | Max abs | Result |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    rows = raw["rows"]
    with (out / "kernel.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})
            if "error" in row:
                lines.append(
                    f"| {row['dtype']} | {len(row['lengths'])} | {max(row['lengths'])} "
                    f"| — | — | — | — | — | {row['error']} |"
                )
                continue
            lines.append(
                f"| {row['dtype']} | {len(row['lengths'])} | {max(row['lengths'])} "
                f"| {row['gather_median_us']:.2f} | {row['sdpa_median_us']:.2f} "
                f"| {row['direct_median_us']:.2f} | {row['direct_first_ms']:.2f} "
                f"| {row['max_abs']:.3g} | {row['status']} |"
            )
    lines.extend(
        [
            "",
            "See [individual samples and memory](kernel.json), [CSV](kernel.csv) "
            "and [methodology](../../docs/kernel.md).",
        ]
    )
    (out / "kernel.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    for name in ("kernel.py", "kernel_bench.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    data = {
        "suite": "kernel",
        "status": "ok",
        "seed": SEED,
        "build": digest.hexdigest(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
        "triton": getattr(triton, "__version__", None),
        "page_size": PAGE,
        "rows": [],
        "warmups": WARMUPS,
        "samples": REPS,
        "calls_per_sample": INNER,
        "command": "python -m branchkv benchmark --suite kernel --backend cuda",
    }
    if not torch.cuda.is_available() or triton is None:
        data.update(status="skipped", reason="CUDA and Triton required.")
    else:
        data["gpu"] = torch.cuda.get_device_name()
        data["capability"] = torch.cuda.get_device_capability()
        for dtype in (torch.float16, torch.bfloat16):
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
                data["skipped"] = "No native BF16 support"
                continue
            for batch in (1, 4, 8):
                for length in (31, 512, 2048, 8192):
                    torch.cuda.empty_cache()
                    profile = dtype == torch.float16 and batch == 1 and length == 2048
                    try:
                        row = measure(
                            [length] * batch, dtype, out / "kernel_profile.json.gz" if profile else None
                        )
                    except Exception as exc:
                        row = dict(
                            status="failed",
                            error=type(exc).__name__,
                            lengths=[length] * batch,
                            dtype=str(dtype),
                        )
                    data["rows"].append(row)
                    if row["status"] != "ok":
                        data["status"] = "failed"
    _write(out, data)
    return data
