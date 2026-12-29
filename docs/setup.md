# Setup and verification

Try a custom prompt directly in the [browser playground](https://chittranshsharma.github.io/BranchKV/?play=1). For a local browser build, install Node 24 and run `npm ci` and `npm run demo` in `web/`. This opens the [CUDA recording](http://127.0.0.1:5173/?trace=cuda). Open [the local playground](http://127.0.0.1:5173/?play=1) to run SmolLM2. For the full paged Qwen engine, choose a setup below and start from the repository root.

## ZeroGPU Space

[Run Qwen in the playground](https://chittranshsharma.github.io/BranchKV/?play=1&cloud=1) with a shared prompt, two instructions and a 16, 32 or 64 token limit. Cloud submissions go to the [Hugging Face Space](https://huggingface.co/spaces/chittussy/BranchKV). The Pages client uses Gradio 6.12 queue function 0 with full snapshots. If changing the event order or SDK version, verify the queue contract in `web/src/cloud.ts`. The [Space entry point](../space/app.py) only exposes the two-branch job. It never opens the local management API. Model weights load at startup, then each GPU call allocates its own [bounded page pool](../branchkv/public_demo.py) and returns structured snapshots with plain text. The pool includes the retained root. The context limit is 1,024 positions per branch, including output and chat formatting.

The viewer reuses [Scene](../web/src/Scene.tsx) and the [snapshot reducer](../web/src/reducer.ts) in a standalone Gradio component. The Space targets Python 3.12, PyTorch 2.8 and Gradio 6.12. The local CLI retains its locked dependency versions. To update a personal Space called BranchKV, select the Gradio SDK and [ZeroGPU hardware](https://huggingface.co/docs/hub/spaces-zerogpu) first. From the repository root, with the local environment installed, run

```bash
npm --prefix web ci
npm --prefix web run build:space
source scripts/env.sh
hf auth login
python space/publish.py YOUR_USERNAME/BranchKV
```

The publisher checks the account and hardware before uploading an explicit file list. It overwrites matching paths. Keep access tokens out of source files. The CUDA integration test in [test_public_demo.py](../tests/test_public_demo.py) compares live GPU data pointers across full prefix pages and private tails. After deploying, generate both answers and click a shared page to verify that all three tables highlight the same slot.

## Windows and Ubuntu under WSL2

Use PowerShell in this folder. The launcher uses Windows Node and runs the Python worker inside the existing Ubuntu distro. The setup step installs project dependencies and builds the viewer. Run it once per checkout. Launch never installs packages.

```powershell
.\BranchKV.ps1 -Setup -Backend cuda
.\BranchKV.ps1 -Backend cuda -Direct
```

For a CPU-only fixture without downloading Qwen, use `.\BranchKV.ps1 -Setup` then `.\BranchKV.ps1`. The byte fixture displays generated IDs. Add `-Empty` to start with an empty pool or `-Port 8766` for a different port. Omit `-Direct` on CUDA to use gathered attention as the control. Stop the server with Ctrl+C.

For individual CLI commands, run `wsl.exe -d Ubuntu` in this directory and use the Ubuntu commands below. Alternatively use a single call such as `wsl.exe -d Ubuntu -e bash -lc 'source scripts/env.sh && python -m branchkv doctor --kernel'`.

## Ubuntu or WSL-only setup

Use Linux x86-64, uv, Python 3.11 or 3.12, Node 24 and npm. The CUDA path also uses an NVIDIA GPU visible in Ubuntu, a compatible host driver and a C compiler for Triton. The tested host has an RTX 3060 with 12 GiB VRAM and 32 GB RAM. See the [actual environment](../artifacts/doctor.json). Allow about 15 GiB free disk for setup, caches and weights. The pinned torch wheel includes CUDA dependencies even for CPU tests. The random fixture itself needs no external model or network. No driver changes or hosted inference credentials are needed.

```bash
bash scripts/setup.sh cuda
npm --prefix web ci
npm --prefix web run build
bash scripts/start.sh --backend cuda --direct
```

For the fixture omit `cuda` from setup and run `bash scripts/start.sh --backend fixture`. Build the viewer from one OS at a time. Reinstall its dependencies on the selected OS if switching between Windows and Linux. Both paths share one source tree.

The setup script uses `uv sync --locked --python 3.11`. An isolated Linux environment, wheel cache and weights live under `$HOME/.local/share/branchkv/runtime`. Set `BKV` to a dedicated Linux data directory before setup and launch to choose another location. The 3,087,467,144-byte safetensors file and tokenizer come from [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/tree/2e1fd397ee46e1388853d2af2c993145b0f1098a). [The download script](../scripts/weights.sh) pins the revision and checks file digests. The model's [Apache 2.0 license](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/blob/2e1fd397ee46e1388853d2af2c993145b0f1098a/LICENSE) travels with that separate download.

## Browser-only replay

```bash
cd web
npm ci
npm run demo
```

The command builds the viewer and opens the [recorded Qwen session](http://127.0.0.1:5173/?trace=cuda). Choose **Fixture** in the header for the [tail split and memory pressure examples](http://127.0.0.1:5173/?trace=1). Both recordings are read-only and require no Python service or GPU. A running inference server serves the same paths on its own port. The [fixture file](../artifacts/demo.jsonl) and [CUDA file](../artifacts/live-cuda.jsonl) contain structural events. To refresh the fixture run `python scripts/demo.py` in the activated environment and rebuild the viewer.

## Verify and reproduce

Run the commands from the project root in Ubuntu after setup. Replace the server command with the fixture variant when using CPU only. The pinned Playwright 1.60 browser installer supports Ubuntu 24.04. With Ubuntu 26.04 under WSL2, use Windows Node and run the browser checks in PowerShell from the same checkout.

```bash
source scripts/env.sh
python -m branchkv doctor
python -m branchkv benchmark --suite smoke
python -m branchkv replay --trace artifacts/demo.jsonl
python -m pytest -q -rs
ruff check branchkv tests scripts
ruff format --check branchkv tests scripts

# CUDA, Triton and the pinned weights
python -m branchkv doctor --kernel
BRANCHKV_GPU_TESTS=1 python -m pytest -q
python -m branchkv benchmark --suite correctness --backend cuda
python -m branchkv benchmark --suite sharing --backend cuda
python -m branchkv benchmark --suite pressure --backend cuda
python -m branchkv benchmark --suite kernel --backend cuda
python -m branchkv benchmark --suite viewer --backend cuda
python -m branchkv serve --backend cuda --model qwen-coder-1.5b --direct
```

Stop other model workers before benchmarking. Add `--out /tmp/branchkv-results` to preserve the bundled measurements. The [benchmark notebook](benchmarks.md) explains the manifest, exclusions, warm-ups, measurements and comparisons.

```bash
cd web
npm run typecheck
npm run lint
npm test
npm run build
npx playwright install chromium
npm run test:e2e
# Only against a disposable fixture at port 8765. Replaces sessions.
npm run test:live
```

The [CI workflow](../.github/workflows/cpu.yml) runs CPU tests and replay on Ubuntu. GPU tests are separately runnable. For frontend development start a fixture on port 8765 and run `npm run dev` from `web/`. Vite proxies the API and WebSocket.

## Limits and troubleshooting

- Only one local user, one model owner and one active forward pass are supported. Keep loopback private. The service has no authentication. Branch names remain in traces. Use nonsensitive names. Session contents disappear on restart.
- **Low free VRAM**. Stop other model processes, use a smaller `--capacity` with `--empty` or switch to the fixture. The engine requires at least 2 GiB of free headroom plus workspace. The default 1,024-page GPU pool is 448 MiB. A 128-page host pool is 56 MiB. Use a logical quota for pressure experiments.
- **Admission refused**. Increase the logical quota or release unused sessions. An atomic task fanout must fit the parent, copy source and all new instructions together. Host capacity is bounded. The implementation uses synchronous transfers and never silently recomputes a lost page.
- **Context limit**. Interactive roots accept 1–8,192 tokens. Requests generate up to 512 tokens per branch, defaulting to 128 through the API. The UI provides a smaller initial budget. A branch stops at 12,288 total positions. The model's full configuration supports 32,768.
- **CUDA unavailable**. Check `nvidia-smi` inside Ubuntu and run the doctor. The gather path works without direct Triton dispatch. The fixture runs without CUDA. No Linux display driver installation is needed in WSL.
- **Missing viewer or connection**. Build before starting the server. Use 127.0.0.1 and the configured port. For a browser without WebGL2 the viewer offers a 2D map and keyboard-accessible table.
- **Weight checksum mismatch**. Keep the failed cache for diagnosis and select a fresh dedicated `BKV` directory for setup. Do not substitute a different revision for a parity run.
