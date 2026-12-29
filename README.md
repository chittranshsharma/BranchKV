![BranchKV — One prefix. Eight coding tasks.](docs/branchkv.svg)

<p align="center">
  <strong>Fork one Qwen prompt into two answers. Inspect the GPU pages they share in 3D.</strong>
</p>
<p align="center">
  <a href="https://github.com/chittranshsharma/BranchKV/actions/workflows/cpu.yml"><img alt="CPU checks" src="https://github.com/chittranshsharma/BranchKV/actions/workflows/cpu.yml/badge.svg?branch=main"></a>
  &nbsp; <strong><a href="https://chittranshsharma.github.io/BranchKV/?play=1&amp;cloud=1">▶ Live Qwen CUDA</a></strong>
  &nbsp; · &nbsp; <a href="https://chittranshsharma.github.io/BranchKV/?play=1&amp;fork=1">Browser fork</a>
  &nbsp; · &nbsp; <a href="https://chittranshsharma.github.io/BranchKV/">RTX 3060 replay</a>
  &nbsp; · &nbsp; <a href="#run-live-inference">Local Qwen</a>
  &nbsp; · &nbsp; <a href="docs/architecture.md">Architecture</a>
  &nbsp; · &nbsp; <a href="docs/kernel.md">Triton kernel</a>
  &nbsp; · &nbsp; <a href="docs/benchmarks.md">Benchmarks</a>
</p>

## One playground, two engines

Switch between **Browser** and **Cloud GPU** at the top of the playground. Each mode keeps its own draft. Switching clears the result and never submits text.

| Mode | Inference | What the map shows |
| --- | --- | --- |
| [Cloud GPU](https://chittranshsharma.github.io/BranchKV/?play=1&cloud=1) | Qwen2.5-Coder on Hugging Face ZeroGPU | Physical page ownership and private writes |
| [Browser](https://chittranshsharma.github.io/BranchKV/?play=1&fork=1) | SmolLM2 on your device | Shared prefill and logical token positions |

### Try the CUDA engine online

**[Choose Cloud GPU in the playground](https://chittranshsharma.github.io/BranchKV/?play=1&cloud=1)** and press **Fork and generate**. Try a common coding problem with “Use Python” on A and “Use JavaScript” on B. Click **g0** in any page table. The same slot lights up in the root and both children. Each full page stores 16 positions. A partial prefix page is copied before either child writes to it.

[![Playground tested against the same Qwen service on a local RTX 3060. The selected page is shared by all three histories.](artifacts/ui/cloud.png)](https://chittranshsharma.github.io/BranchKV/?play=1&cloud=1)

This runs Qwen2.5-Coder-1.5B-Instruct with the [BranchKV allocator](branchkv/engine.py) and [Triton decode kernel](branchkv/kernel.py). Each request has its own pool. **Duplication avoided** compares the KV payload of three independent histories with the unique stored payload, including the retained root. The reserved pool stays fixed.

Pressing **Fork and generate** sends the shared prompt and both tasks to Hugging Face. Use non-sensitive examples. The [free ZeroGPU service](https://huggingface.co/docs/hub/spaces-zerogpu) has queues and daily limits. The demo allows two branches and up to 64 tokens each. For checkpoints, eviction and eight-way runs, use the [local engine](#run-live-inference). [Deployment and tests](docs/setup.md#zerogpu-space)

## Browser playground

**[Fork a prompt on your own device](https://chittranshsharma.github.io/BranchKV/?play=1&fork=1)** · One shared prefill feeds two editable tasks. Both use the same prefix tensors. Then each branch receives its own dense cache. The diagram shows logical positions across 30 layers. Press **S**, **A** or **B** with the board focused to inspect a lane.

[![A live browser run showing 39 shared positions, with independent answers for France and Japan](artifacts/ui/branch.png)](https://chittranshsharma.github.io/BranchKV/?play=1&fork=1)

**[Run a prompt in 3D](https://chittranshsharma.github.io/BranchKV/?play=1)** · No installation, API key or sign-in. Type a prompt and press **Generate**. Cyan tiles show the formatted input. Purple tiles fill as the model writes each answer token to its cache. Drag to rotate, scroll to zoom or select a tile to inspect its layer and token range.

Browser mode runs [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) on your device with WebGPU or WebAssembly. The first run loads roughly **214 MB** including the runtime. The browser can cache the model. Prompts and answers stay in the tab. Small models can make mistakes.

[How the browser measurements work](docs/viewer.md#browser-playground)

## Replay the run

[![Open the interactive 3D demo. A cyan bank of 512 pages is shared by the root and eight Qwen coding tasks. Eight colored tails occupy 32 private pages.](artifacts/ui/cuda.png)](https://chittranshsharma.github.io/BranchKV/)

**What you're looking at** · Qwen2.5-Coder read an 8,192-token repository context once. Eight branches then tackled different tasks, from writing tests to reviewing the code. Each generated 32 tokens. The cyan tiles hold the shared context. The colored strip holds the instructions and answers. [Run manifest](artifacts/live-cuda.json) · [333 events](artifacts/live-cuda.jsonl)

**[Launch the 3D inspector in your browser](https://chittranshsharma.github.io/BranchKV/)**. Click a tile to see its owners or press **Play** to replay the recorded RTX 3060 run. The replay opens without downloading a model.

Jump to a recorded event · [Nine owners, one page](https://chittranshsharma.github.io/BranchKV/?scene=shared) · [Copy on write](https://chittranshsharma.github.io/BranchKV/?scene=copy) · [Spill to RAM](https://chittranshsharma.github.io/BranchKV/?scene=spill) · [2D fallback](https://chittranshsharma.github.io/BranchKV/?2d=1)

<details>
<summary>Run the recordings locally with Node.js 24</summary>

```bash
git clone https://github.com/chittranshsharma/BranchKV.git
cd BranchKV/web
npm ci
npm run demo
```

Open [the CUDA recording](http://127.0.0.1:5173/?trace=cuda) if the browser doesn't launch. Press **/**, enter `g0` and press **Enter**. All nine owners point to one page. Click **tests** in the session tree to isolate its continuation. The gauges show the recorded RTX 3060.

</details>

### Watch two writes split one page

Switch to **Fixture** in the header. At event **8**, two children share a 31-token history with their parent and a saved checkpoint. Only 15 positions in the last page are valid. Step to **10** and **13** to watch each child copy those 15 positions before writing its own token.

[![Fixture replay showing the shared tail g1 splitting into private pages g2 and g3](docs/copy-on-write.gif)](https://chittranshsharma.github.io/BranchKV/?scene=copy)

The checkpoint still owns the original tail. At event **30**, inspect `h0` to follow a page into host RAM. [Viewer controls](docs/viewer.md) · [Static frame](artifacts/ui/copy.png) · [60-second walkthrough](docs/demo.md)

## What changed on a 12 GiB RTX 3060?

For a controlled comparison, both runs cached the same **8,192 shared input tokens plus eight 512-token suffixes** using fixed token IDs. Both used BF16, 16-token pages and the same gathered attention implementation. Each column covers five measured trials after two warm-ups.

| Fixed workload | Eight private copies | Shared prefix |
|:---|---:|---:|
| Occupied GPU slots | 4,352 | **768** |
| Valid KV payload | 1,904 MiB | **336 MiB** |
| Preallocated GPU pool | 1,904 MiB | 1,904 MiB |
| Median time to fill the cache | 19.616 s | **3.859 s** |

Reusing 57,344 token positions cut the valid KV payload by **82.35%**. The pool size and peak PyTorch allocation stayed the same. Sharing saves repeated prefill work. Each new token still runs through the model and attends to its history, so this experiment doesn't measure generation speed.

[Full comparison](artifacts/bench/sharing-cuda.md) · [Individual trials](artifacts/bench/sharing-cuda.csv) · [Manifest and exclusions](artifacts/bench/sharing-cuda.json) · [Hardware](artifacts/doctor.json)

| Question | Evidence |
|:---|:---|
| Does the paged model agree with dense Qwen? | [36 of 36](artifacts/bench/correctness-cuda.md) teacher-forced top-1 choices matched Hugging Face, including checks after eviction and restoration. The largest absolute logit difference was 0.25. |
| What does direct attention save? | [24 FP16 and BF16 cases](artifacts/kernel/kernel.md) passed their tolerances. At batch 1 and 8,192 tokens, one synthetic BF16 layer took 114.60 µs with Triton and 677.71 µs with gather plus SDPA. Pre-staged SDPA won on some smaller shapes. |
| Can a correct prediction hurt? | [Yes](docs/benchmarks.md#pressure). With six slots, a useful hint cut traffic from 3.5 to 0.875 MiB. With four, protecting a future task displaced the next queued task and caused two extra transfers. |

## Inside the engine

```text
React + Three.js ── commands ──▶ FastAPI ── FIFO ──▶ Qwen worker
       ▲                                                │
       │                                      branch page tables
       │                                                │
       └── WebSocket ◀── event ring ◀───────── GPU slots ⇄ RAM slots
                              │
                         JSONL replay
```

- **[Allocator](branchkv/engine.py)** · A fork adds owners to existing pages. A writer gets a private tail. The allocator checks capacity before committing a change and recycles a slot after its last owner leaves.
- **[Inference](branchkv/model.py)** · One worker interleaves independent histories. PyTorch handles chunked prefill. A branch inherits the next-token distribution and keeps its own sampling state.
- **[Paged decode](branchkv/kernel.py)** · A Triton kernel reads keys and values directly through page tables, masks the final partial page and accumulates online softmax in FP32.
- **[Inspector](web/src/Scene.tsx)** · Instanced tiles map to allocator slots. A [versioned event stream](docs/protocol.md) drives the map, branch graph, accessible page table and replay.

The design builds on [PagedAttention](https://arxiv.org/abs/2309.06180) and [prefix caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/). [Memory layout and failure recovery](docs/architecture.md) · [Kernel measurements](docs/kernel.md)

## Run live inference

Start at the **repository root**. Use Ubuntu x86-64 or Ubuntu under WSL2 with `uv`, Python 3.11, Node 24 and npm. For direct decode, use an NVIDIA GPU visible to Ubuntu, a compatible driver and a C compiler. The tested machine has 12 GiB VRAM and 32 GB RAM. Allow about 15 GiB of disk for setup and the pinned Qwen download.

**Windows PowerShell with WSL2**

```powershell
.\BranchKV.ps1 -Setup -Backend cuda
.\BranchKV.ps1 -Backend cuda -Direct
```

**Ubuntu**

```bash
bash scripts/setup.sh cuda
npm --prefix web ci
npm --prefix web run build
bash scripts/start.sh --backend cuda --direct
```

Open [the live inspector](http://127.0.0.1:8765/). Select a branch and press **Generate**. Use **Experiments → Copy on write** in a disposable session. Experiments replace the current session.

<details>
<summary><strong>CPU fixture, troubleshooting and limits</strong></summary>

- **CPU only** · In PowerShell run `.\BranchKV.ps1 -Setup` and then `.\BranchKV.ps1`. On Linux omit `cuda` from setup, build the viewer and use `bash scripts/start.sh --backend fixture`. The small random model emits token IDs.
- **Low GPU memory** · Stop other model workers or reduce `--capacity` and start with `--empty`. Omit `--direct` to try the gather path if Triton is unavailable.
- **No WebGL2** · Open the [2D view](http://127.0.0.1:8765/?2d=1) or use the keyboard-accessible page table.
- **Scope** · One user, one model worker, synchronous host transfers and bounded history. Keep the unauthenticated service on loopback. Traces keep branch names and exclude prompts and completions. BranchKV never executes generated code.

[Full setup and troubleshooting](docs/setup.md) · [Test and benchmark commands](docs/setup.md#verify-and-reproduce)

</details>

## Verify the results

After setup, stop other workers and run from the root in Ubuntu. The first two checks use the CPU. The last two require the pinned model and CUDA.

```bash
source scripts/env.sh
python -m pytest -q -rs
python -m branchkv benchmark --suite smoke --out /tmp/branchkv-results
BRANCHKV_GPU_TESTS=1 python -m pytest -q
python -m branchkv benchmark --suite sharing --backend cuda --out /tmp/branchkv-results
```

[CPU CI](.github/workflows/cpu.yml) checks the engine, redacted recordings, frontend and browser replay. [The benchmark notebook](docs/benchmarks.md) includes the exact commands, raw samples, pressure traces and browser overhead measurements.
