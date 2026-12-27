# BranchKV · viewer · cuda

**ok** · Qwen/Qwen2.5-Coder-1.5B-Instruct · torch.bfloat16 · NVIDIA GeForce RTX 3060

`python scripts/attached.py --backend cuda + node scripts/attached.mjs`

[Manifest and samples](viewer-cuda.json) · [CSV](viewer-cuda.csv)

Medians across measured trials. The linked files include individual samples and warm-ups.
Elapsed time covers work through the last cached token, excluding release and model loading.

| Case | n | events_s | ttft_ms | decode_tokens_s | output_tokens_s | elapsed_ms |
|---|---:|---:|---:|---:|---:|---:|
| telemetry and live 3D | 5 | 53.6398 | 83.0451 | 24.5942 | 23.8399 | 1342.29 |
