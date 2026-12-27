# Architecture

## Read one path through the system

A loopback FastAPI process starts one worker thread. The worker owns one Qwen instance, a fixed device slab and a bounded host slab. Each control request enters a FIFO of at most 64 commands. Each generation job gets one token before it moves to the back of the runnable list. Pending controls run between decode steps. A prefill or scripted preset runs to completion as a command, so pause and cancel latency includes any ongoing command. Eight branches are eight interleaved histories on one CUDA stream.

```mermaid
flowchart LR
  UI[React inspector] -->|REST| Q[Command queue]
  Q --> R[Single writer]
  R --> M[Shared Qwen weights]
  R --> P[Page tables]
  M --> A[RoPE and attention]
  P --> A
  A --> G[Device slab]
  G <-->|Blocking copies| H[Bounded host slab]
  R --> D[Versioned event ring]
  D -->|WebSocket batches| UI
  D --> J[Redacted JSONL]
  J --> T[Python and TS replay]
```

[server.py](../branchkv/server.py) separates command execution from network I/O. [engine.py](../branchkv/engine.py) owns reservations, lifetimes and policy. [model.py](../branchkv/model.py) owns the HF baseline and custom forward path. [kernel.py](../branchkv/kernel.py) has the PyTorch controls and Triton programs. [scenarios.py](../branchkv/scenarios.py) builds the repository prompt from the two original Python files and a deterministic CSV event log. Neither file is executed during inference. The API accepts no local file paths.

## A slot and its owners

Both slabs use contiguous row-major `[slot, layer, K_or_V, 16, kv_head, component]` storage. With L layers, H KV heads and D components the strides in elements are `[L×2×16×H×D, 2×16×H×D, 16×H×D, H×D, D, 1]`. A program addressing one layer must preserve the first stride. A key like `g17` or `h3` is an index within a pool. CUDA addresses remain local to the storage-identity test.

The [pinned Qwen configuration](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/blob/2e1fd397ee46e1388853d2af2c993145b0f1098a/config.json) has 28 layers, 12 query heads, 2 KV heads, dimension 128, tied embeddings, full attention and a 32,768-position maximum. Native BF16 is preferred, with FP16 as the alternative. There are six query heads per KV head. Each two-byte token occupies 28,672 bytes and a slot holds 458,752 bytes. The deterministic CPU Qwen2 fixture has two layers, two KV heads, dimension 16 and FP32 elements, so it stores 512 bytes per token.

Each branch has an ordered page table, token list, model/run identity, parent ID, output count, phase, generator and next-token logits. Its next position is the token count. Each page stores a valid prefix length, first position, owners, last access tick, pins, tier, index and generation. The following invariants hold at command boundaries.

- The page count is the ceiling of length divided by 16. The tail is the only page that can be short.
- Every page has exactly the owners referencing it, including checkpoints. Every page occurs in one tier. The generation increases whenever a slot is claimed in a run.
- A fork can share only the parent's actual token history within this worker. There is no independent string lookup, cross-run reuse or adapter switching. The canonical root is tokenized once. For chat tasks, decoding and retokenizing the candidate boundary verifies all prefix IDs before reusing the suffix. A merge that changes the prefix is retried with another delimiter or rejected.
- A fork copies the table and IDs, references the immutable next-token vector and creates independent sampling state. Checkpoint restore reinstates the exact saved length, table, logits and generator state. Checkpoints are read-only. A fork of a shorter checkpoint reads only its valid positions.
- A private partial tail can receive writes past its valid boundary. An append to a shared partial tail reserves a fresh destination and copies only the valid positions across all layers. A full page always starts a new slot for the next token.

For example, the 31-token experiment keeps root and checkpoint on `g0,g1`. Two children append independently. The first page remains common. The original 15-entry tail stays on `g1` and the children finish on `g2` and `g3`. The [device test](../tests/test_model.py) checks the same underlying storage before the split, then unchanged sibling logits, bytes and dense reference.

## Publication and failure recovery

Before a write, compute the complete active working set including the copy source, restores and fresh slots. Simulate required capacity. Select idle victims, alternate spills and restores when possible and journal every completed move. Pin the active pages, run the model on a provisional table and synchronize before committing new lengths, logits, owners and events. Failure reverses completed migrations and preserves the last committed valid data. Bytes outside the valid length are never read. Generation counters and transfer traffic still advance on rollback because those physical operations happened.

A fork has no slab allocation. Invalid names, duplicate branches and the 64-session limit fail before reference changes. A multi-task fanout releases children already created if a later instruction fails. A branch release removes only its references. Last-reference release makes a slot reusable. Cancelling a branch removes just that job. In a group the other jobs finish and the group reports the interruption. Restart the process after a fatal device failure. Structural traces contain insufficient data to reconstruct weights, prompts, RNG or KV bytes.

## Inference and headroom

The HF baseline uses the same read-only weights and dtype with an independent dense cache. Only the final logits of each chunk are requested. The custom forward projects normalized activations, rotates Q and K at absolute positions using the model's RoPE, and writes rotated K and V. The first prefill uses causal SDPA. Later chunks use a shifted causal mask with at most 256 query rows. Only the final hidden vector reaches the LM head. The CPU fixture uses seeded random weights and raw UTF-8 byte IDs. Generated fixture output is displayed as IDs.

Gather stages one layer at a time and expands KV heads to query heads. The two expanded tensors alone use `2 × length × 12 × 128 × 2` bytes on Qwen, or 48 MiB at 8,192 positions, plus selection scratch. The [direct path](kernel.md) walks the table during single-token decode with FP32 online normalization. Multi-token prefill always uses gather. The single-token output is appended to KV before publication, including a sampled stop token. Interactive root and output budgets are independent. The runtime caps sequences at 12,288 positions and any generation request at 512 tokens per branch.

The CUDA loader checks for 6 GiB free before loading and measures the warm-up peak. Before slab allocation and forwards the engine checks a 2 GiB reserve plus the larger of 512 MiB and the measured transient peak, plus any new slab. Other processes can still consume memory after a check. Default device capacity is 1,024 slots (448 MiB for Qwen). Default host capacity is 128 (56 MiB). Pinning is limited to host slabs at or below 512 MiB. Larger host slabs use pageable RAM up to the 2 GiB limit. The lower device quota changes eligibility without allocating another slab.

## Transfer and policy

A spill transitions from device resident to transferring out to host resident. A restore uses the reverse path, with transferring in as the intermediate state. The source stays owned and pinned until a blocking full-slot copy succeeds. Only then does the page change identity and the source become vacant. A failed copy restores the source state. The single writer prevents competing claims on a staged destination. A full host with no free scratch slot or an oversized active set results in explicit admission refusal. No recomputation, background DMA or unbounded spill storage is used.

The clock advances on each successful nonempty write. Candidates exclude pinned pages and the active table. Minimize the following tuple lexicographically. A larger value protects a page.

| Policy | First field | Second field | Remaining fields |
|---|---|---|---|
| LRU | 0 | 0 | Last use, partial flag, slot index |
| Queue | 0 | Highest owner's FIFO rank | Same |
| Hint | Highest active owner bonus | Highest owner's FIFO rank | Same |

A queue of size N gives the first submitted owner rank N and the last rank 1. Others get zero. The hint bonus is `(1 + children) / (1 + delay + age)` through age 16, then zero. Delays and ages are in write ticks. Only declared hints or currently queued work are visible. The transfer reason logs the alternative policies' choices for the same candidates. The [pressure study](benchmarks.md#pressure) includes an accurate hint that caused extra transfers because the policy ranked it above queued work.

## Prior work

The design builds on [PagedAttention](https://arxiv.org/abs/2309.06180) and the motivation for [prefix caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/). [SGLang](https://arxiv.org/abs/2312.07104) describes automatic prefix discovery, and [Hydragen](https://arxiv.org/abs/2402.05099) explores batching shared-prefix reads. BranchKV focuses on explicit forks, observable ownership and a controlled workflow-hint comparison. The [queue-aware eviction discussion](https://github.com/vllm-project/vllm/issues/48485), [scheduler blocking report](https://github.com/sgl-project/sglang/issues/46952) and [host pressure report](https://github.com/LMCache/LMCache/issues/7340) inform the baselines and failure tests.
