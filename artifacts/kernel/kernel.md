# Single-layer decode attention

Status **ok**.
Device NVIDIA GeForce RTX 3060. Synthetic Qwen layout, no model generation.

Medians in microseconds from CUDA events, including any gaps between launches. Each of 7 samples averages 8 calls after first invocation and 2 warm-ups.
Gather includes staging and attention. SDPA uses already staged keys and values. Direct reads slots in place. First direct wall time in ms can include compilation or cache loading.

| Type | Batch | Max tokens | Gather µs | SDPA µs | Direct µs | First direct ms | Max abs | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| torch.float16 | 1 | 31 | 157.07 | 33.39 | 67.46 | 615.61 | 0.000488 | ok |
| torch.float16 | 1 | 512 | 156.05 | 39.01 | 102.37 | 337.11 | 0.000122 | ok |
| torch.float16 | 1 | 2048 | 179.20 | 62.08 | 106.62 | 339.71 | 6.1e-05 | ok |
| torch.float16 | 1 | 8192 | 730.13 | 191.56 | 125.01 | 358.25 | 3.05e-05 | ok |
| torch.float16 | 4 | 31 | 193.08 | 45.26 | 70.64 | 0.16 | 0.000488 | ok |
| torch.float16 | 4 | 512 | 211.98 | 92.15 | 124.78 | 0.25 | 0.000122 | ok |
| torch.float16 | 4 | 2048 | 886.71 | 336.08 | 121.94 | 0.29 | 6.1e-05 | ok |
| torch.float16 | 4 | 8192 | 3481.29 | 1417.85 | 316.32 | 0.60 | 3.05e-05 | ok |
| torch.float16 | 8 | 31 | 194.31 | 44.31 | 72.00 | 0.16 | 0.000488 | ok |
| torch.float16 | 8 | 512 | 415.50 | 159.64 | 114.59 | 0.22 | 0.000244 | ok |
| torch.float16 | 8 | 2048 | 1538.15 | 674.18 | 156.57 | 0.40 | 0.000122 | ok |
| torch.float16 | 8 | 8192 | 6467.21 | 2574.59 | 548.89 | 0.88 | 6.1e-05 | ok |
| torch.bfloat16 | 1 | 31 | 187.97 | 47.14 | 67.26 | 225.65 | 0.00391 | ok |
| torch.bfloat16 | 1 | 512 | 198.40 | 55.44 | 117.25 | 323.15 | 0.000977 | ok |
| torch.bfloat16 | 1 | 2048 | 191.38 | 60.73 | 113.68 | 332.73 | 0.000488 | ok |
| torch.bfloat16 | 1 | 8192 | 677.71 | 183.26 | 114.60 | 348.46 | 0.000244 | ok |
| torch.bfloat16 | 4 | 31 | 183.66 | 46.03 | 76.34 | 0.16 | 0.00391 | ok |
| torch.bfloat16 | 4 | 512 | 198.22 | 84.74 | 114.24 | 0.23 | 0.000977 | ok |
| torch.bfloat16 | 4 | 2048 | 772.47 | 311.98 | 116.95 | 0.27 | 0.000488 | ok |
| torch.bfloat16 | 4 | 8192 | 3356.80 | 1330.33 | 297.69 | 0.62 | 0.000244 | ok |
| torch.bfloat16 | 8 | 31 | 195.30 | 48.33 | 68.11 | 0.20 | 0.00781 | ok |
| torch.bfloat16 | 8 | 512 | 393.49 | 159.47 | 113.06 | 0.24 | 0.00195 | ok |
| torch.bfloat16 | 8 | 2048 | 1501.70 | 605.29 | 158.81 | 0.41 | 0.000977 | ok |
| torch.bfloat16 | 8 | 8192 | 6460.70 | 2512.81 | 603.90 | 0.86 | 0.000244 | ok |

See [individual samples and memory](kernel.json), [CSV](kernel.csv) and [methodology](../../docs/kernel.md).
