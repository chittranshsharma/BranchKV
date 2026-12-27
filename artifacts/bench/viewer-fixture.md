# BranchKV · viewer · fixture

**ok** · Qwen2 byte fixture · torch.float32 · CPU

`python -m branchkv benchmark --suite viewer --backend fixture`

[Manifest and samples](viewer-fixture.json) · [CSV](viewer-fixture.csv) · [Trace](viewer-fixture.jsonl) (telemetry on)

Medians across measured trials. The linked files include individual samples and warm-ups.
Elapsed time covers work through the last cached token, excluding release and model loading.

| Case | n | events_s | ttft_ms | decode_tokens_s | output_tokens_s | elapsed_ms |
|---|---:|---:|---:|---:|---:|---:|
| telemetry off | 5 | 0.000 | 3.009 | 1103.371 | 1035.588 | 30.900 |
| telemetry on | 5 | 2199.053 | 3.161 | 1043.654 | 977.357 | 32.741 |

Excluded 1 entries. Full list in JSON.
- Live 3D needs a separate attached browser run.
