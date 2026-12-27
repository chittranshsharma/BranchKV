# BranchKV · sharing · fixture

**ok** · Qwen2 byte fixture · torch.float32 · CPU

`python -m branchkv benchmark --suite sharing --backend fixture`

[Manifest and samples](sharing-fixture.json) · [CSV](sharing-fixture.csv) · [Trace](sharing-fixture.jsonl) (511 × 4 + 64 common fork)

Medians across measured trials. The linked files include individual samples and warm-ups.
Elapsed time covers work through the last cached token, excluding release and model loading.

| Case | n | occupied | unique_bytes | pool_bytes | reused_tokens | elapsed_ms |
|---|---:|---:|---:|---:|---:|---:|
| 512 × 1 + 64 common private | 5 | 36 | 294912 | 294912 | 0 | 7.7527 |
| 512 × 1 + 64 common fork | 5 | 36 | 294912 | 294912 | 0 | 8.16207 |
| 512 × 4 + 64 common private | 5 | 144 | 1179648 | 1179648 | 0 | 38.4183 |
| 512 × 4 + 64 common fork | 5 | 48 | 393216 | 1179648 | 1536 | 21.4451 |
| 511 × 4 + 64 common private | 5 | 144 | 1177600 | 1179648 | 0 | 46.2414 |
| 511 × 4 + 64 common fork | 5 | 51 | 415744 | 1179648 | 1533 | 13.6369 |
| 512 × 4 + 0 common private | 5 | 128 | 1048576 | 1048576 | 0 | 22.5579 |
| 512 × 4 + 0 common fork | 5 | 32 | 262144 | 1048576 | 1536 | 5.93279 |
| 512 × 4 + 64 distinct private | 5 | 144 | 1179648 | 1179648 | 0 | 30.286 |
| 512 × 4 + 64 distinct fork | 5 | 144 | 1179648 | 1179648 | 0 | 31.2212 |
| 2048 × 4 + 128 common private | 5 | 544 | 4456448 | 4456448 | 0 | 170.872 |
| 2048 × 4 + 128 common fork | 5 | 160 | 1310720 | 4456448 | 6144 | 63.2103 |
| 8192 × 8 + 512 common private | 5 | 4352 | 35651584 | 35651584 | 0 | 3596.05 |
| 8192 × 8 + 512 common fork | 5 | 768 | 6291456 | 35651584 | 57344 | 797.422 |

Excluded 32 entries. Full list in JSON.
- Bounded local sweep prioritizes controls and endpoint sizes.
