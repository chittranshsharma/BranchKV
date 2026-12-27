"""Finite, deterministic benchmark workloads for the real Engine."""

from __future__ import annotations

import hashlib
import json
import random
import statistics
from time import perf_counter_ns

import torch

SEED = 6413
# (max absolute error, mean absolute error, relative L2), fixed before running.
TOLERANCES = {
    torch.float32: (2e-5, 2e-6, 2e-5),
    torch.float16: (0.25, 0.03, 0.02),
    torch.bfloat16: (1.5, 0.16, 0.08),
}


def stream(model, index, count):
    """Exact raw token IDs. Distinct stream labels rule out accidental prefix hits."""
    if not count:
        return []
    rng = random.Random(SEED + index)
    ids = [index]
    while len(ids) < count:
        token = rng.randrange(model.vocab_size)
        if token not in model.eos:
            ids.append(token)
    return ids


def require(condition, reason):
    if not condition:
        raise AssertionError(reason)


def _ms(start):
    return (perf_counter_ns() - start) / 1e6


def _release(engine):
    engine.check()
    for name in list(engine.branches):
        engine.release(name)
    engine.check()
    remaining = engine.metrics()["occupied"]
    require(remaining == 0, "released slots still occupied")
    return remaining


class Measurement:
    """One fresh Engine, warmed weights. Stop before verification and release."""

    def __init__(self, engine):
        self.engine = engine
        self.cuda = engine.model.device.type == "cuda"
        self.decoded = self.prefilled = 0
        self.decode_ms = self.prefill_ms = 0.0
        self.ttft, self.queue = [], []
        self.events_before = len(engine.events)
        if self.cuda:
            self.start = torch.cuda.Event(enable_timing=True)
            self.end = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            self.start.record()
        self.arrival = perf_counter_ns()

    def prefill(self, name, ids, *, append=False):
        start = perf_counter_ns()
        if append:
            self.engine.append(name, ids)
        else:
            self.engine.prefill(name, ids)
        self.prefill_ms += _ms(start)
        self.prefilled += len(ids)

    def decode(self, name, request=None):
        start = perf_counter_ns()
        tokens = self.engine.generate(name, 1)
        self.decode_ms += _ms(start)
        self.decoded += len(tokens)
        if request:
            require(tokens, "no token emitted")
            arrival, service = request
            self.queue.append((service - arrival) / 1e6)
            self.ttft.append(_ms(arrival))
        return tokens

    def finish(self, expected=None):
        gpu = None
        if self.cuda:
            self.end.record()
            self.end.synchronize()
            gpu = self.start.elapsed_time(self.end)
        elapsed = _ms(self.arrival)
        engine = self.engine
        count = len(engine.events) - self.events_before
        actual = {k: v.ids for k, v in engine.branches.items()}
        if expected is not None:
            require(actual == expected, "fixed token history mismatch")
        digest = hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()
        metrics = engine.metrics()
        row = {
            **metrics,
            "elapsed_ms": elapsed,
            "cuda_ms": gpu,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated() if self.cuda else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved() if self.cuda else None,
            "occupied_bytes": metrics["occupied"] * 16 * engine.model.bytes_per_token,
            "tokens_sha256": digest,
            "emitted_tokens": self.decoded,
            "prefill_tokens": self.prefilled,
            "prefill_ms": self.prefill_ms,
            "decode_ms": self.decode_ms,
            "ttft_ms": statistics.mean(self.ttft) if self.ttft else None,
            "queue_ms": statistics.mean(self.queue) if self.queue else None,
            "requests": [dict(queue_ms=q, ttft_ms=t) for q, t in zip(self.queue, self.ttft)],
            "prefill_tokens_s": 1000 * self.prefilled / self.prefill_ms if self.prefill_ms else None,
            "decode_tokens_s": 1000 * self.decoded / self.decode_ms if self.decode_ms else None,
            "aggregate_tokens_s": 1000 * (self.prefilled + self.decoded) / elapsed,
            "output_tokens_s": 1000 * self.decoded / elapsed,
            "event_count": count,
            "events_s": 1000 * count / elapsed,
            "recomputed_tokens": 0,  # The engine only swaps, never recomputes.
        }
        row["released_pages_left"] = _release(engine)
        return row


def sharing(engine, *, root, branches, suffix, common, shared):
    prefixes = [stream(engine.model, 1 if common else i + 1, root) for i in range(branches)]
    continuations = [stream(engine.model, 32 + i, suffix) for i in range(branches)]
    trace = Measurement(engine)
    for i, ids in enumerate(prefixes):
        if shared and i and ids == prefixes[0]:
            engine.fork("b0", f"b{i}")
        else:
            trace.prefill(f"b{i}", ids)
    if suffix:
        for i, ids in enumerate(continuations):
            trace.prefill(f"b{i}", ids, append=True)
    expected = {f"b{i}": prefixes[i] + continuations[i] for i in range(branches)}
    row = trace.finish(expected)
    denominator = root * branches
    row["requested_prefix_tokens"] = denominator
    row["prefix_hit_rate"] = row["reused_tokens"] / denominator
    return row


def pressure(engine, *, first, hints):
    """One FIFO burst. The second resumption is disclosed only by an optional hint."""
    roots = {name: stream(engine.model, i, 32) for i, name in enumerate("abcd", 1)}
    prompts = {name: stream(engine.model, i, 1) for i, name in enumerate([first, "b"], 32)}
    trace = Measurement(engine)
    trace.prefill("a", roots["a"])
    engine.fork("a", "x")
    engine.pause("a")
    engine.pause("x")
    for branch in ("b", "c"):
        trace.prefill(branch, roots[branch])
        engine.pause(branch)

    # D and the first resumed request arrive together, in that order.
    arrival = perf_counter_ns()
    engine.set_queue([first])
    cold = "c" if first == "x" else "x"
    hint_start = perf_counter_ns()
    if hints != "missing":
        target = cold if hints == "wrong" else "b"
        engine.hint(target, delay=1, children=1, age=32 if hints == "stale" else 0)
        if hints == "tied":
            engine.hint(cold, delay=1, children=1)
    hint_ms = _ms(hint_start)
    trace.prefill("d", roots["d"])
    engine.cancel("d")
    engine.set_queue([])
    outputs = {}
    for name in (first, "b"):
        service = perf_counter_ns()
        engine.resume(name)
        trace.prefill(name, prompts[name], append=True)
        outputs[name] = trace.decode(name, (arrival, service))
        engine.pause(name)
        arrival = perf_counter_ns()
    expected = {"a": roots["a"], "b": roots["b"], "c": roots["c"], "x": roots["a"]}
    for name, ids in outputs.items():
        expected[name] = expected[name] + prompts[name] + ids
    row = trace.finish(expected)
    row["hint_ms"] = hint_ms
    return row


def viewer_workload(engine):
    """Run unchanged for off, engine telemetry only, or attached live viewer."""
    root = stream(engine.model, 1, 128)
    trace = Measurement(engine)
    trace.prefill("root", root)
    engine.fork("root", "a")
    engine.fork("root", "b")
    first = True
    for _ in range(16):
        for branch in ("a", "b"):
            request = (trace.arrival, trace.arrival) if first else None
            trace.decode(branch, request)
            first = False
    return trace.finish()


def _compare(model, ids, scores, branch):
    expected = model.dense(ids).float().cpu()
    actual = scores.float().cpu()
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    if not finite:
        return {"branch": branch, "n": len(ids), "finite": False, "within_tolerance": False}
    delta = (expected - actual).abs()
    errors = (
        float(delta.max()),
        float(delta.mean()),
        float(delta.norm() / expected.norm().clamp_min(1e-12)),
    )
    row = dict(
        branch=branch,
        n=len(ids),
        finite=True,
        max_abs=errors[0],
        mean_abs=errors[1],
        relative_l2=errors[2],
        within_tolerance=all(v <= t for v, t in zip(errors, TOLERANCES[model.dtype])),
        disagreement=int(expected.argmax()) != int(actual.argmax()),
    )
    for name, logits in [("dense", expected), ("paged", actual)]:
        values, indices = logits.topk(2)
        row[name + "_top2"] = list(zip(indices.tolist(), values.tolist()))
        row[name + "_margin"] = float(values[0] - values[1])
    return row


@torch.inference_mode()
def correctness(engine, *, root, steps):
    """Teacher forcing on independent histories, plus free-running greedy decoding."""
    m = engine.model
    ids = stream(m, 1, root)
    forced = {name: stream(m, index, steps) for index, name in enumerate(("a", "b"), 32)}
    positions = []
    engine.prefill("a", ids)
    engine.fork("a", "b")
    a, b = engine.branches["a"], engine.branches["b"]
    require(a.pages[0] is b.pages[0], "first page was not shared")
    positions.append(_compare(m, ids, a.logits, "root"))
    first = engine.slab[a.pages[0].slot].clone()
    sibling = b.logits.clone()
    other_ids = stream(m, 2, engine.metrics()["quota"] * 16)
    engine.prefill("other", other_ids)
    require(a.pages[0].tier == "h", "pressure did not spill the prefix")
    engine.cancel("other")
    histories = {"a": list(ids), "b": list(ids)}
    intact = False
    for i in range(steps):
        for name in ("a", "b"):
            token = forced[name][i]
            engine.append(name, [token])
            histories[name].append(token)
            branch = engine.branches[name]
            require(branch.ids == histories[name], "teacher history drift")
            positions.append(_compare(m, histories[name], branch.logits, name))
            if i == 0 and name == "a":
                a, b = engine.branches["a"], engine.branches["b"]
                require(b.ids == ids and torch.equal(b.logits, sibling), "sibling changed")
                page = a.pages[0]
                intact = page.tier == "g" and torch.equal(first, engine.slab[page.slot])
                require(intact, "restored first page changed")
                require(a.pages[-1] is not b.pages[-1], "tail did not split")
    # Restart independently so dense and paged each sample their own greedy continuation.
    engine.release("a")
    engine.release("b")
    engine.prefill("greedy", ids)
    predicted = engine.generate("greedy", steps)
    greedy, margins = [], []
    for _ in range(steps):
        scores = m.dense(ids + greedy).float()
        best = scores.topk(2).values
        margins.append(float(best[0] - best[1]))
        greedy.append(int(scores.argmax()))
        if greedy[-1] in m.eos:
            break
    require(engine.branches["greedy"].ids == ids + predicted, "last sampled ID was not cached")
    metrics = engine.metrics()
    return {
        "positions": positions,
        "max_abs": max((p.get("max_abs", 0.0) for p in positions), default=0),
        "top1_disagreements": sum(p.get("disagreement", False) for p in positions),
        "within_tolerance": all(p["within_tolerance"] for p in positions),
        "greedy_expected": greedy,
        "greedy_dense_margins": margins,
        "greedy_actual": predicted,
        "greedy_equal": greedy == predicted,
        "restored_bytes": metrics["restore_bytes"],
        "first_page_exact": intact,
        "released_pages_left": _release(engine),
    }
