# Direct paged decode attention

[Source](../branchkv/kernel.py) · [Model integration](../branchkv/model.py) · [CUDA tests](../tests/test_kernel.py) · [Benchmark](../branchkv/kernel_bench.py) · [All shapes](../artifacts/kernel/kernel.md) · [Raw JSON](../artifacts/kernel/kernel.json) · [CSV](../artifacts/kernel/kernel.csv)

The question is how much it costs to read one layer's KV for one new token per sequence. The control gathers scattered slots, expands grouped-query heads and calls PyTorch scaled dot-product attention (SDPA). The Triton path follows the page table and computes attention in place. A third path runs SDPA on already expanded, contiguous keys and values to expose the cost of staging.

## Reproduce

Run from the repository root in Ubuntu after [setup](../README.md). From PowerShell, enter `wsl.exe -d Ubuntu` in that directory first. The first three commands need CUDA and Triton but no model download.

```bash
source scripts/env.sh
python -m branchkv doctor --kernel
python -m pytest -q tests/test_kernel.py
python -m branchkv benchmark --suite kernel --backend cuda

# With the pinned model available
BRANCHKV_GPU_TESTS=1 python -m pytest -q tests/test_model.py
python -m branchkv benchmark --suite correctness --backend cuda
python -m branchkv serve --backend cuda --direct
```

The server defaults to the gathered implementation. With `--direct`, a one-token chunk uses Triton after the model applies RoPE to Q and K and writes the new K and V. The length includes that new token, so it can attend to itself. Longer chunks still use gathered SDPA with causal masking. The model serves one sequence at a time. Larger batches below exercise the kernel interface independently.

## From a logical token to a load

The contiguous slab has shape `[slot, 28, 2, 16, 2, 128]`. A layer view has shape `[slot, K_or_V, token, kv_head, dim]` and retains the original stride between slots. For query head `h`, the KV head is `h // 6`. Logical token `t` maps to the following offsets in elements relative to the start of that layer view.

```text
slot = table[b, t // 16]
k    = slot * cache.stride(0) + ((t % 16) * 2 + h // 6) * 128 + d
v    = k + 16 * 2 * 128
```

A query is contiguous with shape `[B, 12, 128]`. Each row of the table has enough columns for the longest sequence, and each batch item has its own length. The model validates host slot IDs and rejects duplicates within a single sequence. The device masks out-of-range slot loads, marks invalid inputs via nonfinite normalization and never reads unused tail positions. Those positions get score −∞ so they contribute zero probability even if stale storage contains NaNs.

### Online normalization

The page mapping follows [PagedAttention](https://arxiv.org/abs/2309.06180). The reduction uses an [online softmax normalizer](https://arxiv.org/abs/1805.02867). For each query head, keep a running maximum `m`, denominator `z` and unnormalized weighted value vector `a` in FP32. Initially these are −∞, 0 and a zero vector. A page contributes scores `s = Kq / sqrt(128)` after masking.

```text
m_next = max(m, max(s))
scale  = exp(m - m_next)
w      = exp(s - m_next)
a      = scale * a + sum_i(w_i * V_i)
z      = scale * z + sum_i(w_i)
m      = m_next
```

Rescaling the old numerator and denominator keeps previous pages in the new exponent range. The result is `a / z` rounded to the query dtype. There is no context-length tensor of scores.

The `_walk` grid has one program per batch row, query head and split. Split `r` visits logical pages `r, r + S, r + 2S, …`. This gives a small batch more work to schedule in parallel. Width is the padded table width in pages.

| Width | Splits S | Intermediate storage |
|---|---:|---|
| 1–8 | 1 | Direct output |
| 9–64 | 4 | Four partial reductions per query head |
| 65–256 | 16 | Sixteen partial reductions per query head |
| 257 or more | 32 | Thirty-two partial reductions per query head |

For multiple splits, `_merge` first finds the largest partial maximum `M`. It weights each partial numerator and denominator by `exp(m_r − M)`, sums each and divides once. Empty splits have zero numerator and denominator and maximum −∞. The thresholds are fixed heuristics. A short row in a wide ragged batch may launch mostly empty programs.

### Workspace bound

For `S > 1`, the partial tensor requests `B × 12 × S × (128 + 2) × 4` bytes. At 8,192 tokens and batch one this is 199,680 bytes (195 KiB), plus a 3 KiB output. The two-byte KV for that single layer occupies 8 MiB before expansion. Gathering it into twelve query heads takes 48 MiB for K and V alone. These sizes describe tensor contents. Allocator rounding and transient indexing buffers can change measured peak bytes.

## What the benchmark tests

The [harness](../branchkv/kernel_bench.py) generates random Q and KV tensors with CUDA seed 839. It uses a random permutation of slots and a slice of layer 13 in a 28-layer allocation to keep realistic strides. Each batch has uniform sequence length in the timing sweep. The dedicated [ragged tests](../tests/test_kernel.py) mix lengths from 1 to 8,192, poison invalid tails with NaNs, permute pages and require finite output. The [model test](../tests/test_model.py) also checks that single-token direct decode never calls the GQA expansion operator.

For each shape, the harness measures direct, gather and pre-staged SDPA in that order. It records the first synchronized wall time separately. This includes possible compilation, disk cache loading and launch setup. A warm compiler cache prevents interpreting it as a clean compile time. Two warm-ups precede seven timed samples, each the elapsed CUDA event interval for eight calls divided by eight. Intervals can include dispatch gaps. Peak allocated bytes are incremental above that path's warmed baseline, which already holds tensors for the SDPA control.

Tests check all three error metrics against gathered output. Relative error is `norm(direct − gather) / norm(gather)`. The JSON also compares each implementation against FP32 SDPA on the longest row using the original low-precision inputs cast to FP32. This checks numerical scale under a different accumulation path. It cannot restore precision lost when generating the inputs.

| Dtype | Max absolute limit | Mean absolute limit | Relative L2 limit |
|---|---:|---:|---:|
| FP16 | 0.003 | 0.0002 | 0.002 |
| BF16 | 0.03 | 0.0015 | 0.015 |

End-to-end teacher forcing uses separate [logit thresholds and greedy checks](benchmarks.md#correctness-under-pressure). It includes embeddings, projections, attention, the MLP and output head. The single-layer benchmark excludes all but attention and its staging.

## Measured on an RTX 3060

[All 24 shapes](../artifacts/kernel/kernel.md) passed on sm_86 with torch 2.7.1+cu126 and Triton 3.3.1. Each dtype covered 12 combinations of batches 1, 4 and 8 with lengths 31, 512, 2,048 and 8,192. These are the largest observed errors per metric across each dtype's 12 rows.

| Dtype | Max absolute | Mean absolute | Relative L2 | Gather vs FP32, relative L2 | Direct vs FP32, relative L2 |
|---|---:|---:|---:|---:|---:|
| FP16 | 0.0004883 | 0.00003253 | 0.0003180 | 0.0002951 | 0.0002145 |
| BF16 | 0.0078125 | 0.00028761 | 0.0024870 | 0.0022911 | 0.0016905 |

**Baseline choice changes the conclusion.** Direct had a lower median than staging plus SDPA on all 24 shapes. Pre-staged SDPA beat direct on 12 shapes, including every 31-token case. The table shows selected medians of seven samples per path. The first call uses milliseconds, the steady-state columns use microseconds.

| Dtype | Batch | Tokens | Gather + SDPA µs | Pre-staged SDPA µs | Direct µs | First direct ms |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 1 | 31 | 157.07 | 33.39 | 67.46 | 615.61 |
| FP16 | 1 | 2,048 | 179.20 | 62.08 | 106.62 | 339.71 |
| BF16 | 1 | 31 | 187.97 | 47.14 | 67.26 | 225.65 |
| BF16 | 1 | 512 | 198.40 | 55.44 | 117.25 | 323.15 |
| BF16 | 1 | 2,048 | 191.38 | 60.73 | 113.68 | 332.73 |
| BF16 | 1 | 8,192 | 677.71 | 183.26 | 114.60 | 348.46 |
| BF16 | 4 | 8,192 | 3,356.80 | 1,330.33 | 297.69 | 0.62 |
| BF16 | 8 | 8,192 | 6,460.70 | 2,512.81 | 603.90 | 0.86 |

At batch one and 8,192 BF16 tokens, direct samples ranged from 112.21 to 146.02 µs. The measured additional peak was 202,752 bytes (198 KiB) for direct and 54,525,952 bytes (52 MiB) for gather. This is consistent with the bounded split tensor and the cost of indexing and expanding KV. The test does not measure memory bandwidth or prove that every possible alternative gather implementation has the same cost.

For short contexts there is little useful work per launch. The 31-token direct path launches one kernel, while the 512-token path adds a merge. There is no separate launch-only measurement to assign an exact share of time to overhead. A useful next test would group query heads that read the same KV head and compare the extra register pressure with fewer repeated reads.

## Reading the profiler

The [compressed Chrome trace](../artifacts/kernel/kernel_profile.json.gz) contains one instrumented FP16 call per path at batch one and length 2,048. Decompress it locally with `gzip -dc artifacts/kernel/kernel_profile.json.gz > /tmp/branchkv-profile.json`. Timestamps and durations are in microseconds. Lane 1 holds CPU dispatch spans and lane 2 holds CUDA activity.

| Path | CPU dispatch span | Named CUDA spans |
|---|---:|---|
| Gather | 11,260.80 µs | Two index operations, 29.27 µs total. Two copies, 76.46 µs. Two flash attention spans, 59.76 µs. |
| Direct | 396.87 µs | `_walk` 30.07 µs and `_merge` 1.57 µs. |

The trace identifies extra indexing and copy kernels on the gathered path. The profiler grouped unclassified CUDA spans under `other CUDA`. Some enclose the named kernels, so summing all durations double-counts time. In particular, `gpu_cumulative_us` includes these overlaps across both operations. CPU dispatch can overlap GPU execution and the profiler strongly perturbs this first captured gather. Use the event medians for comparative timing. Multiplying a profiler span by 28 cannot predict model latency.
