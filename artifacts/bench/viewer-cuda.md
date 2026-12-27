# BranchKV · viewer · cuda

**ok** · Qwen/Qwen2.5-Coder-1.5B-Instruct · torch.bfloat16 · NVIDIA GeForce RTX 3060

`python -m branchkv benchmark --suite viewer --backend cuda`

[Manifest and samples](viewer-cuda.json) · [CSV](viewer-cuda.csv) · [Trace](viewer-cuda.jsonl) (telemetry on)

Medians across measured trials. The linked files include individual samples and warm-ups.
Elapsed time covers work through the last cached token, excluding release and model loading.

| Case | n | events_s | ttft_ms | decode_tokens_s | output_tokens_s | elapsed_ms |
|---|---:|---:|---:|---:|---:|---:|
| telemetry off | 5 | 0.000 | 70.970 | 28.653 | 27.755 | 1152.928 |
| telemetry on | 5 | 60.322 | 75.652 | 27.745 | 26.810 | 1193.601 |

Excluded 1 entries. Full list in JSON.
- Live 3D needs a separate attached browser run.
