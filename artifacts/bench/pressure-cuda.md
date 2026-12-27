# BranchKV · pressure · cuda

**ok** · Qwen/Qwen2.5-Coder-1.5B-Instruct · torch.bfloat16 · NVIDIA GeForce RTX 3060

`python -m branchkv benchmark --suite pressure --backend cuda`

[Manifest and samples](pressure-cuda.json) · [CSV](pressure-cuda.csv) · [Trace](pressure-cuda.jsonl) (x q4 hint wrong)

Medians across measured trials. The linked files include individual samples and warm-ups.
Elapsed time covers work through the last cached token, excluding release and model loading.

| Case | n | spill_bytes | restore_bytes | wait_ms | ttft_ms | queue_ms | elapsed_ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| x q10 lru missing | 5 | 0 | 0 | 0 | 89.7805 | 19.1625 | 293.766 |
| x q10 queue missing | 5 | 0 | 0 | 0 | 89.7615 | 19.1829 | 296.865 |
| x q10 hint correct | 5 | 0 | 0 | 0 | 90.43 | 19.3411 | 297.648 |
| x q10 hint missing | 5 | 0 | 0 | 0 | 89.7705 | 19.2012 | 295.686 |
| x q10 hint wrong | 5 | 0 | 0 | 0 | 91.4398 | 19.3259 | 300.319 |
| x q10 hint stale | 5 | 0 | 0 | 0 | 90.482 | 19.0371 | 298.06 |
| x q10 hint tied | 5 | 0 | 0 | 0 | 89.9062 | 19.1214 | 295.243 |
| x q6 lru missing | 5 | 2293760 | 1376256 | 1.0747 | 96.2067 | 20.3609 | 309.725 |
| x q6 queue missing | 5 | 1835008 | 917504 | 0.907646 | 94.7658 | 20.4224 | 305.41 |
| x q6 hint correct | 5 | 917504 | 0 | 0.293927 | 92.7369 | 20.8156 | 302.138 |
| x q6 hint missing | 5 | 1835008 | 917504 | 0.821127 | 94.0459 | 20.6231 | 306.01 |
| x q6 hint wrong | 5 | 1835008 | 917504 | 0.743512 | 93.7361 | 20.4505 | 304.356 |
| x q6 hint stale | 5 | 1835008 | 917504 | 0.85716 | 97.4419 | 20.7364 | 315.079 |
| x q6 hint tied | 5 | 2293760 | 1376256 | 1.23382 | 99.1183 | 21.3622 | 321.054 |
| x q4 lru missing | 5 | 3670016 | 1835008 | 1.61251 | 99.6086 | 20.7898 | 320.618 |
| x q4 queue missing | 5 | 3670016 | 1835008 | 1.79885 | 95.7348 | 20.2478 | 311.835 |
| x q4 hint correct | 5 | 3211264 | 1376256 | 1.41341 | 94.2432 | 20.2143 | 306.582 |
| x q4 hint missing | 5 | 3670016 | 1835008 | 1.59675 | 97.5095 | 20.5187 | 314.775 |
| x q4 hint wrong | 5 | 3670016 | 1835008 | 1.60604 | 98.7411 | 20.9599 | 316.705 |
| x q4 hint stale | 5 | 3670016 | 1835008 | 1.76475 | 97.2788 | 20.4203 | 315.818 |
| x q4 hint tied | 5 | 3670016 | 1835008 | 1.72027 | 97.9432 | 20.8826 | 315.326 |
| c q10 lru missing | 5 | 0 | 0 | 0 | 91.32 | 19.4278 | 300.799 |
| c q10 queue missing | 5 | 0 | 0 | 0 | 96.0076 | 19.5511 | 312.061 |
| c q10 hint correct | 5 | 0 | 0 | 0 | 96.3224 | 20.1296 | 315.372 |
| c q10 hint missing | 5 | 0 | 0 | 0 | 94.4159 | 19.6382 | 307.523 |
| c q10 hint wrong | 5 | 0 | 0 | 0 | 97.9917 | 21.0215 | 320.818 |
| c q10 hint stale | 5 | 0 | 0 | 0 | 94.2222 | 19.6158 | 310.043 |
| c q10 hint tied | 5 | 0 | 0 | 0 | 94.9421 | 20.6322 | 311.651 |
| c q6 lru missing | 5 | 917504 | 0 | 0.243725 | 94.2988 | 20.8726 | 309.551 |
| c q6 queue missing | 5 | 917504 | 0 | 0.284259 | 95.7704 | 21.1011 | 314.046 |
| c q6 hint correct | 5 | 917504 | 0 | 0.325015 | 94.0559 | 21.1238 | 310.606 |
| c q6 hint missing | 5 | 917504 | 0 | 0.271834 | 92.7312 | 20.758 | 304.284 |
| c q6 hint wrong | 5 | 1835008 | 917504 | 0.834422 | 95.4595 | 20.8857 | 309.771 |
| c q6 hint stale | 5 | 917504 | 0 | 0.260513 | 95.148 | 21.1351 | 308.965 |
| c q6 hint tied | 5 | 1835008 | 917504 | 0.879193 | 97.3818 | 21.1151 | 314.732 |
| c q4 lru missing | 5 | 2752512 | 917504 | 1.17002 | 100.183 | 20.8828 | 325.749 |
| c q4 queue missing | 5 | 2752512 | 917504 | 1.04172 | 94.2397 | 20.0818 | 307.352 |
| c q4 hint correct | 5 | 3211264 | 1376256 | 1.37109 | 96.4836 | 20.6553 | 313.365 |
| c q4 hint missing | 5 | 2752512 | 917504 | 1.06211 | 95.5233 | 20.8329 | 311.587 |
| c q4 hint wrong | 5 | 2752512 | 917504 | 1.12261 | 97.1612 | 21.7176 | 317.592 |
| c q4 hint stale | 5 | 2752512 | 917504 | 1.02559 | 95.6423 | 20.7483 | 312.919 |
| c q4 hint tied | 5 | 3211264 | 1376256 | 1.30863 | 97.025 | 20.6373 | 313.341 |
