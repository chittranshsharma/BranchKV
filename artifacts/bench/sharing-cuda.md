# BranchKV · sharing · cuda

**ok** · Qwen/Qwen2.5-Coder-1.5B-Instruct · torch.bfloat16 · NVIDIA GeForce RTX 3060

`python -m branchkv benchmark --suite sharing --backend cuda`

[Manifest and samples](sharing-cuda.json) · [CSV](sharing-cuda.csv) · [Trace](sharing-cuda.jsonl) (511 × 4 + 64 common fork)

Medians across measured trials. The linked files include individual samples and warm-ups.
Elapsed time covers work through the last cached token, excluding release and model loading.

| Case | n | occupied | unique_bytes | pool_bytes | reused_tokens | elapsed_ms |
|---|---:|---:|---:|---:|---:|---:|
| 512 × 1 + 64 common private | 5 | 36 | 16515072 | 16515072 | 0 | 139.426 |
| 512 × 1 + 64 common fork | 5 | 36 | 16515072 | 16515072 | 0 | 138.294 |
| 512 × 4 + 64 common private | 5 | 144 | 66060288 | 66060288 | 0 | 544.483 |
| 512 × 4 + 64 common fork | 5 | 48 | 22020096 | 66060288 | 1536 | 257.619 |
| 511 × 4 + 64 common private | 5 | 144 | 65945600 | 66060288 | 0 | 561.558 |
| 511 × 4 + 64 common fork | 5 | 51 | 23281664 | 66060288 | 1533 | 264.172 |
| 512 × 4 + 0 common private | 5 | 128 | 58720256 | 58720256 | 0 | 388.389 |
| 512 × 4 + 0 common fork | 5 | 32 | 14680064 | 58720256 | 1536 | 102.569 |
| 512 × 4 + 64 distinct private | 5 | 144 | 66060288 | 66060288 | 0 | 554.625 |
| 512 × 4 + 64 distinct fork | 5 | 144 | 66060288 | 66060288 | 0 | 551.213 |
| 2048 × 4 + 128 common private | 5 | 544 | 249561088 | 249561088 | 0 | 1825.53 |
| 2048 × 4 + 128 common fork | 5 | 160 | 73400320 | 249561088 | 6144 | 564.82 |
| 8192 × 8 + 512 common private | 5 | 4352 | 1996488704 | 1996488704 | 0 | 19616.1 |
| 8192 × 8 + 512 common fork | 5 | 768 | 352321536 | 1996488704 | 57344 | 3859.02 |

Excluded 32 entries. Full list in JSON.
- Bounded local sweep prioritizes controls and endpoint sizes.
