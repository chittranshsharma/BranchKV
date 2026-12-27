# Using the inspector

Open the [interactive demo](https://chittranshsharma.github.io/BranchKV/) in a browser. Drag the map, select a tile, or press Play to start over. **Replay highlights** in the sessions panel opens the [shared prefix](https://chittranshsharma.github.io/BranchKV/?scene=shared), [first copy](https://chittranshsharma.github.io/BranchKV/?scene=copy) or [first spill](https://chittranshsharma.github.io/BranchKV/?scene=spill). Use the header to switch recordings. On a phone, tap the session name at the top left to see the highlights.

To run the recordings locally, use Node 24 and run `npm ci` and `npm run demo` in `web/`. Both versions open on the final event by default. The live engine controls below require [local inference](setup.md).

The [Pages workflow](../.github/workflows/pages.yml) builds a separate static viewer after relevant changes on main. It checks Chromium under the repository subpath before deploying only `web/pages-dist/`. To reproduce those checks from `web/`, run `npm run build:pages`, `npx playwright install chromium` and `npm run test:pages`. Set `PAGES_TEST_URL` to the published URL including the trailing slash to test the deployed version.

| Recording | What to look for |
|---|---|
| [CUDA](../artifacts/live-cuda.jsonl) · `?trace=cuda` | Press **/**, enter `g0` and press Enter. The root and eight tasks share the page. Select a task in the tree to follow its private pages. |
| [Fixture](../artifacts/demo.jsonl) · `?trace=1` | Inspect `g1` at event 8, `g2` at 10 and `g3` at 13. At event 30 the host slot `h0` holds a spilled page. |

The CUDA gauges show the recorded device. Neither recording starts inference or connects to a live worker. **Download trace** saves the selected JSONL. For a live session, follow the [setup guide](setup.md).

The memory map draws a device and a host bank. One tile is a reusable pool slot across all layers. A cyan double mark means multiple owners. Single-owner pages use the branch color. Transfer endpoints use amber. Hover for occupancy and click to keep the inspector open. Read the generation before comparing the same index at two different times.

- Select a branch to highlight its pages. **Output** shows generated text for live CUDA or token IDs for a fixture. Use **More branch actions** for checkpoints, restore, release, eight forks and interleaved generation.
- Press **/** to find a slot. Bare digits mean the device. Enter **h0** for host slot zero. **F** fits a selection, **Home** resets the camera, **?** lists shortcuts. Drag to orbit, right-drag to pan, scroll to zoom.
- Use **Page table** for keyboard inspection or **Branch graph** for lineage. The 2D map is automatic when WebGL2 is unavailable. Add `?2d=1` to request it. Reduced motion suppresses transition effects.
- The timeline follows the live head until you seek. Arrow keys step and Space toggles playback outside controls. **Event log** filters events. **Return to live** exits history. History never rewinds inference. Use **Download trace** for JSONL or **Screenshot** for the displayed state with the output panel excluded.
- **Experiments** replaces current work. **Engine settings** controls the logical page quota and contains reset. Reset clears all sessions. **Load bundled example** creates an additional independent root.

![Partial tail split in fixture replay](../artifacts/ui/copy.png)

## Rendering and checks

[Scene.tsx](../web/src/Scene.tsx) uses instanced tiles, dynamic per-instance attributes and shader interpolation. Coordinates are derived from slot keys and the pool shape. Connections follow event sources and destinations. Canvas rendering is demand driven except when the frame probe is enabled. The recorded replay is a small structural trace, with no model runtime in the browser.

The [Playwright tests](../web/tests/) look for a patch of cyan in the PNG read from the WebGL backing store and click the corresponding pixel. They check the inspector, both splits, disabled history controls, transfers, reconnect, generation controls, release to zero and no-WebGL keyboard navigation. Screenshots cover [1440×900](../artifacts/ui/desktop.png), [1280×720](../artifacts/ui/compact.png), [390×844](../artifacts/ui/mobile.png) and the [mobile drawer](../artifacts/ui/drawer.png).

## Frame measurements

Run from `web/` after building. Use an idle port 5173. Live tests and benchmarks require a disposable fixture server on port 8765 and replace its state. Run `bash scripts/start.sh --backend fixture` from the project root in another Ubuntu terminal. In PowerShell use `.\BranchKV.ps1` from the root. For the following commands use npm.cmd and npx.cmd in PowerShell if necessary.

```bash
npx playwright install chromium
npm run test:e2e
npm run test:live
npm run bench
npm run bench -- --live
```

To select full Chromium for tests, set `$env:BRANCHKV_GPU='1'` in PowerShell or `export BRANCHKV_GPU=1` in Bash. This selects a channel, without guaranteeing acceleration. Check the actual renderer. Set BRANCHKV_CAPTURE to 1 to replace the screenshot set. The frame script defaults to full headless Chromium. Use `--software` for a separate SwiftShader run or `--headed` for a visible browser.

The [probe](../web/tests/frames.mjs) enables continuous rendering with `?measure=1`. It samples WebGL frame callback timestamps between first and last timeline updates. Two warm-ups precede five measured trials. Percentiles use nearest rank on the pooled intervals. FPS equals interval count divided by elapsed seconds. These numbers measure render callbacks, without measuring monitor presentation, end-to-end input latency or CUDA kernel duration.

| Chromium 148 headless, RTX 3060 ANGLE D3D11, 1440×900 | Slots | Intervals | p50 | p95 | FPS |
|---|---:|---:|---:|---:|---:|
| [Recorded fixture at 8×](../artifacts/ui/replay.md) | 4,352 | 7,941 | 5.6 ms | 8.6 ms | 179.75 |
| [Live CPU fixture](../artifacts/ui/live.md) | 1,152 | 503 | 5.4 ms | 27.4 ms | 122.27 |

The [recording](../artifacts/ui/frames.jsonl) has 240 events. Each live trial forks eight tasks and generates 64 IDs per branch. Live updates can coalesce in a WebSocket batch. Read the [raw replay](../artifacts/ui/replay.json) and [live intervals](../artifacts/ui/live.json) for browser, canvas dimensions, hashes and individual runs. The separate [CUDA overhead experiment](benchmarks.md#attached-browser) uses a smaller serving workload.
