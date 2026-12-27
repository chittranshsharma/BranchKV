# A 60-second walkthrough

Start `bash scripts/start.sh --backend cuda --direct --empty` from a prepared Ubuntu checkout. Open [live](http://127.0.0.1:8765/) and [recorded fixture](http://127.0.0.1:8765/?trace=1) in two tabs. Keep the [measured comparison](../artifacts/bench/sharing-cuda.md) ready. Use the fixture server for a no-weights rehearsal. Its outputs are numeric IDs.

| Time | Action | Check |
|---|---|---|
| 0–10 s | Choose **Load example**, then **Prefill** with 2,048 tokens. | The example is a sliding-window counter, tests and event log. The root occupies 128 slots. |
| 10–20 s | Open **More branch actions**, choose **Fork eight tasks**, then confirm. Jump to `g0` with **/**. Start **Generate all** with a small budget. | Nine owners share the first page. The root remains available. Each child has its own instruction and streamed answer. |
| 20–32 s | Switch to the **Trace · Fixture** tab. Scrub to event 8, then 10. Inspect `g2` and choose **Fit page**. | The recorded 31-token root ends on a 15-token tail. Left copies only those entries. Right still has 31 tokens. |
| 32–45 s | Stay in replay. Scrub to 30 and inspect `h0`. Use the event log to follow its restore. | A 32-page quota forces a spill. The source stays owned through transfer start. Transfer end commits the new tier. |
| 45–55 s | Revisit 10 and 14. Compare `g1`, `g2` and `g3` in the page table. | The checkpoint retains the 15-token tail. Right changes only at its own append. The [GPU test](../tests/test_model.py) independently checks sibling bytes and next logits. |
| 55–60 s | Show the final two rows of the comparison. | Eight independent histories occupied 4,352 slots. Explicit forks occupied 768. Both used a 1,904 MiB pool. These are fixed-ID cache fills. |

To cause the split yourself, choose **Experiments**, **Copy on write**, **Run experiment** in a disposable live session. Experiments replace the current session. **Memory pressure** and **Bad prediction** reproduce the two movement scenarios. The [live CUDA capture](../artifacts/live-cuda.json) describes an independent 8,192-token chat run with eight 32-token outputs.
