# BranchKV benchmark notebook

Sharing an 8,192-token prefix across eight branches cut median time to cache the fixed workload from **19.616 s to 3.859 s**. Occupancy fell from 4,352 to 768 slots. Peak torch allocation stayed the same.

Workflow hints had mixed results. At six slots a correct hint reduced transfer traffic from 3.5 MiB to 0.875 MiB in one arrival order. At four slots an accurate hint displaced the next queued request and increased traffic.

These are controlled comparisons within BranchKV on one RTX 3060. The workload uses fixed token IDs. The interactive coding demo adds chat instructions and model-generated answers, so its page counts will differ. No other serving engine was timed.

## Reproduce and inspect

After [setup](../README.md), run from the repository root in Ubuntu. To start in PowerShell, enter `wsl.exe -d Ubuntu` from that directory and run the same block. The smoke test on the CPU needs no model download. The kernel benchmark uses synthetic CUDA tensors. The other CUDA suites require the pinned weights.

```bash
source scripts/env.sh
python -m branchkv benchmark --suite smoke --backend fixture
python -m branchkv doctor --kernel
python -m branchkv benchmark --suite smoke --backend cuda
python -m branchkv benchmark --suite correctness --backend cuda
python -m branchkv benchmark --suite sharing --backend cuda
python -m branchkv benchmark --suite pressure --backend cuda
python -m branchkv benchmark --suite viewer --backend cuda
python -m branchkv benchmark --suite kernel --backend cuda
python -m branchkv replay --trace artifacts/bench/pressure-cuda.jsonl
```

Reruns overwrite the corresponding report. Add `--out /tmp/branchkv-run` to a benchmark to keep the checked-in evidence. The [runner](../branchkv/benchmark.py) reads the saved JSON to generate CSV and Markdown. JSON includes the source digest at capture time, arguments, model revision, seed, manifest, excluded combinations and every trial. A JSONL trace covers **one identified example** from each suite and includes release. The kernel uses a profiler trace instead.

| Suite | CUDA report | Raw samples | Trace | CPU fixture |
|---|---|---|---|---|
| Smoke | [Summary](../artifacts/bench/smoke-cuda.md) | [JSON](../artifacts/bench/smoke-cuda.json) · [CSV](../artifacts/bench/smoke-cuda.csv) | [31 tokens](../artifacts/bench/smoke-cuda.jsonl) | [Report](../artifacts/bench/smoke-fixture.md) |
| Correctness | [Summary](../artifacts/bench/correctness-cuda.md) | [JSON](../artifacts/bench/correctness-cuda.json) · [CSV](../artifacts/bench/correctness-cuda.csv) | [Gather](../artifacts/bench/correctness-cuda.jsonl) | [Report](../artifacts/bench/correctness-fixture.md) |
| Sharing | [Summary](../artifacts/bench/sharing-cuda.md) | [JSON](../artifacts/bench/sharing-cuda.json) · [CSV](../artifacts/bench/sharing-cuda.csv) | [511-token fork](../artifacts/bench/sharing-cuda.jsonl) | [Report](../artifacts/bench/sharing-fixture.md) |
| Pressure | [Summary](../artifacts/bench/pressure-cuda.md) | [JSON](../artifacts/bench/pressure-cuda.json) · [CSV](../artifacts/bench/pressure-cuda.csv) | [Wrong hint](../artifacts/bench/pressure-cuda.jsonl) | [Report](../artifacts/bench/pressure-fixture.md) |
| Engine telemetry | [Summary](../artifacts/bench/viewer-cuda.md) | [JSON](../artifacts/bench/viewer-cuda.json) · [CSV](../artifacts/bench/viewer-cuda.csv) | [Events enabled](../artifacts/bench/viewer-cuda.jsonl) | [Report](../artifacts/bench/viewer-fixture.md) |
| One-layer attention | [Summary](../artifacts/kernel/kernel.md) | [JSON](../artifacts/kernel/kernel.json) · [CSV](../artifacts/kernel/kernel.csv) | [Kernel analysis](kernel.md) | CUDA only |

### How to read the numbers

- [Hardware probe](../artifacts/doctor.json) recorded Ubuntu 26.04 under WSL2, a GeForce RTX 3060 (sm_86, 12 GiB), Python 3.11.15, torch 2.7.1+cu126, CUDA build 12.6, Triton 3.3.1 and Transformers 4.53.3. CUDA model runs used [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/tree/2e1fd397ee46e1388853d2af2c993145b0f1098a) in BF16. The two-layer CPU fixture has random FP32 weights, 512 bytes per token and no GPU measurements.
- Each timed engine trial starts with a fresh allocator and already loaded weights. The sharing, pressure and viewer comparisons use gathered attention, serialized calls and a single model owner. Trials −2 and −1 are warm-ups when present. Tables use medians of measured trials. Cases run in fixed order on one machine, so small timing differences can reflect drift. Inspect individual samples before attributing a change to a policy.
- [Workload timing](../branchkv/workloads.py) starts after pool construction and ends at a synchronized boundary before validation and release. Wall time uses a monotonic clock. CUDA events span the same work including GPU idle gaps between host submissions. Peak torch counters reset before engine creation and include the resident model, pool and temporary allocations. Prior reservations can survive across trials.
- `prefill_tokens_s` includes forced appends. `decode_tokens_s` counts generated IDs per second spent in generation. `output_tokens_s` divides those IDs by the entire workload time. `aggregate_tokens_s` also counts actual prefill work. Forked IDs require no forward pass and add zero to this last numerator. Time to first token (TTFT) runs from workload request arrival through the first token returned by the engine, including its KV write. It excludes browser transport and painting.
- For a nonempty stream with index `i`, cache ID `i` first, then draw from Python `random.Random(6413 + i).randrange(vocab_size)` using one generator per stream, skipping EOS. CUDA used vocabulary size 151,936 and skipped 151643 and 151645. No extra BOS, template or task tokens are inserted. The common root uses index 1, distinct roots start at 1 by branch, and private suffixes start at 32 by branch. All supplied IDs reach storage, including the final ID. The runner checks full histories and compares their digests across matched arms.

## Correctness under pressure

Each row is a deterministic check. [HF dense](../branchkv/model.py) rebuilds an independent cache from the exact history using the same immutable weights. The candidate forks the root, fills its device quota from a different stream to spill the prefix, cancels the filler and alternates four forced writes on each sibling. This gives nine comparisons per row including the root. The 257-token case crosses the 256-token prefill boundary. Triton handles single-token chunks only.

| Path | Root | Worst absolute error | Worst mean absolute error | Worst relative L2 | Top-1 differences | Restores in pages |
|---|---:|---:|---:|---:|---:|---:|
| Gather | 31 | 0.21875 | 0.04035 | 0.02545 | 0/9 | 6 |
| Gather | 257 | 0.17969 | 0.03220 | 0.01584 | 0/9 | 17 |
| Triton | 31 | 0.25000 | 0.05024 | 0.01961 | 0/9 | 6 |
| Triton | 257 | 0.18750 | 0.03041 | 0.01423 | 0/9 | 17 |

Each column takes its own maximum over positions. The predeclared BF16 logit limits were 1.5, 0.16 and 0.08, respectively, with relative L2 defined as `norm(candidate − dense) / norm(dense)`. All values were finite. **One tie matters**. At length 259 on branch `a`, the dense and paged top two scores both read 6.59375 for IDs 31210 and 271. Argmax agreed, but there is no margin against a future rounding change. The [raw positions](../artifacts/bench/correctness-cuda.json) preserve both top-two lists and margins.

Separately, independent greedy continuations agreed on all four IDs in each row. They were `[21660, 36723, 24041, 244]` for 31 tokens and `[220, 16, 15, 15]` for 257. The restored first page matched exactly, the sibling retained its IDs and logits, and final occupancy was zero in all four cases. [The CUDA storage test](../tests/test_model.py) checks that both initial page tables point to the same device storage, then verifies the sibling's tensors after a private write. These short checks do not establish general output equivalence on long chats.

## Sharing

### Theoretical payload

The [model geometry](../branchkv/model.py) gives `2 × 28 × 2 × 128 × 2 = 28,672` bytes per cached token for K and V, layers, KV heads, head dimension and bytes per element. A 16-token slot spans all layers and holds 448 KiB. The 12 query heads share the two KV heads.

| Ideal page-aligned history | Stored token copies | Occupied slots | Valid payload |
|---|---:|---:|---:|
| Eight independent histories of 8,192 + 512 tokens | 69,632 | 4,352 | 1,904 MiB |
| One prefix of 8,192 plus eight private suffixes of 512 | 12,288 | 768 | 336 MiB |

The **82.35%** reduction is arithmetic for valid KV payload. This calculation excludes the model, allocator, workspace, metadata and any extra retained parent. It says nothing about device-wide memory savings or generation speed.

### Measured CUDA sharing

The private arm prefills every history independently. The fork arm prefills `b0` once and shares it only on exact ID equality. All branches, including `b0`, then ingest their own fixed suffix in prefill chunks. The test has no sampling, so TTFT and generated tokens/s do not apply. Both arms allocate enough device slots for the private case with zero host slots. The full sweep omits 32 additional size combinations, listed with reasons in the manifest.

Values below are **private → fork enabled**. Wall times are medians of five trials per arm after two warm-ups. Slot and byte counts come from the final allocator state before release. All 98 trials including warm-ups passed the history and accounting checks and returned to zero occupied slots after release.

| Root | Branches | Suffix per branch | Control | Slots | Valid KV MiB | Elapsed ms |
|---:|---:|---:|---|---:|---:|---:|
| 512 | 1 | 64 | Single branch | 36 → 36 | 15.75 → 15.75 | 139.4 → 138.3 |
| 512 | 4 | 64 | Aligned | 144 → 48 | 63 → 21 | 544.5 → 257.6 |
| 511 | 4 | 64 | Partial tail | 144 → 51 | 62.891 → 22.203 | 561.6 → 264.2 |
| 512 | 4 | 0 | Prefix only | 128 → 32 | 56 → 14 | 388.4 → 102.6 |
| 512 | 4 | 64 | Distinct roots | 144 → 144 | 63 → 63 | 554.6 → 551.2 |
| 2,048 | 4 | 128 | Aligned | 544 → 160 | 238 → 70 | 1,825.5 → 564.8 |
| 8,192 | 8 | 512 | Aligned | 4,352 → 768 | 1,904 → 336 | 19,616.1 → 3,859.0 |

The [511-token trace](../artifacts/bench/sharing-cuda.jsonl) explains why a **shorter** prompt occupied three more shared slots. Only 31 pages were full. At sequences 10, 13 and 16, the first three writers each copied 15 valid tokens (430,080 bytes) out of slot `g31`. The fourth writer already had sole ownership. Each branch ended with one unused token position, so 51 occupied slots held 22.3125 MiB of capacity with 112 KiB of internal fragmentation. Slot IDs are indices in the engine slab.

### What changed at 8,192 tokens

All eight histories ended at 8,704 IDs with matching digests across both modes. Logical page references count each branch's entries. The unique payload counts valid token positions once per occupied slot. The pool covers every allocated slot, including idle ones. The following medians use the same five measured trials per arm.

| Observation | Private | Fork enabled |
|---|---:|---:|
| Logical page references | 4,352 | 4,352 |
| Prefix IDs reused / requested | 0 / 65,536 | 57,344 / 65,536 |
| Actual IDs processed by forward passes | 69,632 | 12,288 |
| Prefill tokens/s of actual work | 3,550 | 3,195 |
| CUDA event interval, seconds | 19.616 | 3.859 |
| Occupied slot capacity, MiB | 1,904 | 336 |
| Preallocated device pool, MiB | 1,904 | 1,904 |
| Torch allocated at end / peak, MiB | 4,858.85 / 4,921.86 | 4,858.85 / 4,921.86 |
| Torch reserved at end / peak, MiB | 5,360 / 5,360 | 5,360 / 5,360 |
| Device-wide free / total at end, MiB | 5,844 / 12,287.5 | 5,844 / 12,287.5 |

In this process loading the model added 2,944.40 MiB to torch allocations. A short 256 + 1 token warm-up measured 25.38 MiB of temporary allocations over its baseline. Device free memory after warm-up was 7,750 MiB. Peak allocations during the long run include much larger working tensors. Releasing references returns slots to the pool, and torch may retain reserved blocks.

Wall times in seconds were `19.616, 19.419, 19.421, 19.718, 19.940` private and `3.859, 3.853, 3.854, 3.867, 3.860` shared. The fork arm avoided 87.5% of requested prefix work. **Processed tokens per second fell** while the job finished sooner. Long-context suffixes account for a larger fraction of the remaining work. Each suffix still attends to the prefix. This experiment measures the time to store a fixed workload and makes no claim about sampling speed.

### Why the live coding run occupied 544 slots

The [live CUDA check](../artifacts/live-cuda.json) used direct decode with the bundled repository. It retained the 8,192-token parent and eight children. Each of the 512 root pages had nine owners. The [redacted trace](../artifacts/live-cuda.jsonl) shows 17–21 instruction tokens per child, 152 in total. Each child generated and cached 32 tokens. The 49–53 private positions per child needed four pages each, giving `512 + 8 × 4 = 544` occupied slots. The 8,600 valid positions used 235.15625 MiB of the occupied 238 MiB in a 448 MiB pool.

The [checker](../scripts/check_live.py) verified eight distinct nonempty streams in memory and compared replayed tables with live state. It exported no answers. The trace's independent-byte counter includes the retained parent. This is a functional check with different suffix lengths and ownership from the fixed workload above.

To reproduce, launch `python -m branchkv serve --backend cuda --direct --port 8766` in one Ubuntu terminal. In another, source `scripts/env.sh` and run `python scripts/check_live.py --disposable-port 8766`. Use a fresh disposable server because the checker resets its session and rewrites both live artifacts.

## Pressure

**Which page should leave first?** In each trial four 32-token roots use different ID streams. Prefill `a`, fork `x`, pause both, then prefill and pause `b` and `c`. Request `d` arrives alongside a resumption of `x` or `c`. Only this first resumption is visible in the queue. Prefill and cancel `d`, resume the queued branch, append ID 32, generate one token and pause it. Only then does `b` arrive for ID 33 and one generated token. Its future use can be disclosed by a hint. Thus each trial has one cancellation, two timed resumptions and no recomputation.

All cases use the same ten device and ten host slots. A quota of ten accommodates the eight-page high point. Six holds the first three roots, forcing a decision at `d`. Four causes eviction even before hints arrive, yet fits a three-page active continuation. The engine swaps full 448 KiB slots synchronously and refuses impossible reservations. Pressure comes from the quota, with no intentional GPU exhaustion.

[Victim selection](../branchkv/engine.py) excludes active or pinned pages and evicts the smallest tuple. LRU compares last write clock, full before partial on ties, then slot number. Queue-aware LRU puts current queue rank ahead of this order. The hint policy puts the maximum owner bonus ahead of queue rank. The bonus is `(1 + children) / (1 + delay + age)` through age 16 measured in successful writes, then zero. The trials use delay 1 and one child. A correct hint names `b`, a wrong one names the idle alternative, a tie names both at the same clock, and a stale hint starts at age 32. Missing and expired hints reduce to queue-aware LRU.

### Measured CUDA transfers

Page moves were identical across five measured runs per case. Each cell gives **out / in**. To get total traffic in MiB, add both counts and multiply by 0.4375. Every policy moved zero pages at quota ten.

| First request | Quota | LRU | Queue | Correct | Missing | Wrong | Stale | Tied |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| x | 6 | 5 / 3 | 4 / 2 | 2 / 0 | 4 / 2 | 4 / 2 | 4 / 2 | 5 / 3 |
| x | 4 | 8 / 4 | 8 / 4 | 7 / 3 | 8 / 4 | 8 / 4 | 8 / 4 | 8 / 4 |
| c | 6 | 2 / 0 | 2 / 0 | 2 / 0 | 2 / 0 | 4 / 2 | 2 / 0 | 4 / 2 |
| c | 4 | 6 / 2 | 6 / 2 | 7 / 3 | 6 / 2 | 6 / 2 | 6 / 2 | 7 / 3 |

### Timing and counterexamples

The table shows selected medians from [all 42 cases](../artifacts/bench/pressure-cuda.md), five trials per row. Copy wait sums wall time inside blocking copies over the entire trace. Queue and TTFT take the mean of two request measurements within each trial before the median. The first request waits for `d`, the second arrives immediately before service. The JSON retains both requests.

| First / quota | Policy | Copy wait ms | Queue ms | TTFT ms | Total ms |
|---|---|---:|---:|---:|---:|
| x / 10 | LRU | 0 | 19.16 | 89.78 | 293.77 |
| x / 6 | LRU | 1.075 | 20.36 | 96.21 | 309.72 |
| x / 6 | Queue | 0.908 | 20.42 | 94.77 | 305.41 |
| x / 6 | Correct | 0.294 | 20.82 | 92.74 | 302.14 |
| x / 6 | Tied | 1.234 | 21.36 | 99.12 | 321.05 |
| c / 6 | LRU | 0.244 | 20.87 | 94.30 | 309.55 |
| c / 6 | Wrong | 0.834 | 20.89 | 95.46 | 309.77 |
| c / 4 | LRU | 1.170 | 20.88 | 100.18 | 325.75 |
| c / 4 | Queue | 1.042 | 20.08 | 94.24 | 307.35 |
| c / 4 | Correct | 1.371 | 20.66 | 96.48 | 313.37 |

- **A useful hint.** At six slots with `x` first, LRU evicts the oldest pages shared by `a` and `x`. Queue awareness saves `x` but puts `b` at risk. Correct hints protect both resumptions, making `c` the victim. Traffic falls from 3.5 MiB under LRU to 0.875 MiB. The measured trial means for TTFT ranged from 94.69–98.63 ms for LRU and 91.21–94.19 ms for correct hints.
- **A misleading hint.** At six slots with `c` first, LRU can safely evict `a` and `x`'s shared pages. Protecting idle `x` instead forces `b` out and back. LRU wins on traffic and median TTFT. Tied hints can also overprotect unrelated pages.
- **A correct hint that loses.** At four slots, `a` has already spilled. A hint for `b` outweighs the known queue position of `c`, so admitting `d` displaces `c`. Restoring and extending `c` takes three slots and displaces one page of `b` anyway. Compared with queue-aware LRU the result is two extra transfers and a higher median TTFT. Plain LRU also moved fewer pages, though its observed TTFT was higher.

Submitting a nonempty hint set took a median 4.28 µs across 120 measured submissions, including the two-hint case. This times insertion only. The workload supplies declarations directly and measures no cost for inferring a workflow from code. All policies compute alternative victim orders for diagnostics. For example, the [wrong-hint trace](../artifacts/bench/pressure-cuda.jsonl) at sequence 38 records a hint decision that disagrees with both alternatives.

Five fixed-order trials and small transfers are weak evidence for a latency ranking. All 294 pressure trials including warm-ups completed with zero occupied slots after release, no admission failures and two distinct final history digests, one per arrival order. A next experiment would protect submitted work before comparing predictions.

## Engine telemetry

The [viewer workload](../branchkv/workloads.py) prefills 128 IDs, forks twice, then alternates 16 greedy calls per child. Both arms reached the same token histories. Timing begins before prefill, and TTFT is for the first child only. The following are in-process measurements with no browser attached, five measured trials per row.

| Telemetry | Events | Events/s | TTFT ms | Decode tokens/s | Output tokens/s | Total ms |
|---|---:|---:|---:|---:|---:|---:|
| Off | 0 | 0 | 70.97 | 28.65 | 27.76 | 1,152.93 |
| On | 72 | 60.32 | 75.65 | 27.75 | 26.81 | 1,193.60 |

The median elapsed time rose by 40.67 ms. The event counter excludes the initial snapshot and final releases. These rows isolate event creation and metric collection. They cannot estimate WebSocket, browser rendering or display frame time.

## Attached browser

A third run of the 128-token viewer workload used the same model, greedy histories and 1,024 + 128 slots. A real WebSocket client rendered the production build in headless Chromium 148 on the RTX 3060 via ANGLE D3D11 at 1440×900. The [seven recorded runs](../artifacts/attached/viewer-cuda.json) include two warm-ups. The token history digest matched the two unattached arms. All seven finished with zero occupied slots.

| Mode | n | Events/s | TTFT ms | Decode tokens/s | Output tokens/s | Total ms |
|---|---:|---:|---:|---:|---:|---:|
| [Telemetry and 3D](../artifacts/attached/viewer-cuda.md) | 5 | 53.64 | 83.05 | 24.59 | 23.84 | 1,342.29 |

The attached median was 148.69 ms above telemetry alone. The trials used separate processes and the attached arm enabled continuous rendering, so the gap includes scheduling and load variation. The [browser timestamps](../artifacts/attached/browser-cuda.json) span all seven runs and brief inter-trial gaps. Across 2,095 callbacks, p50 was 5.6 ms and p95 was 6.6 ms. See [active-window frame measurements](viewer.md#frame-measurements) for the separate 4,352-slot replay.

After building the viewer, start `python scripts/attached.py --backend cuda` in an activated Ubuntu terminal. From the repository root in a second terminal with Node installed, run `node scripts/attached.mjs`. The client waits for a live WebGL canvas and triggers the dedicated measurement server at port 8767. Stop that server after the run.
