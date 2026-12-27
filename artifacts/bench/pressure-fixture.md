# BranchKV · pressure · fixture

**ok** · Qwen2 byte fixture · torch.float32 · CPU

`python -m branchkv benchmark --suite pressure --backend fixture`

[Manifest and samples](pressure-fixture.json) · [CSV](pressure-fixture.csv) · [Trace](pressure-fixture.jsonl) (x q4 hint wrong)

Medians across measured trials. The linked files include individual samples and warm-ups.
Elapsed time covers work through the last cached token, excluding release and model loading.

| Case | n | spill_bytes | restore_bytes | wait_ms | ttft_ms | queue_ms | elapsed_ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| x q10 lru missing | 5 | 0 | 0 | 0.000 | 2.461 | 0.594 | 8.589 |
| x q10 queue missing | 5 | 0 | 0 | 0.000 | 2.486 | 0.587 | 8.645 |
| x q10 hint correct | 5 | 0 | 0 | 0.000 | 2.451 | 0.588 | 8.556 |
| x q10 hint missing | 5 | 0 | 0 | 0.000 | 2.422 | 0.574 | 8.580 |
| x q10 hint wrong | 5 | 0 | 0 | 0.000 | 2.429 | 0.572 | 8.504 |
| x q10 hint stale | 5 | 0 | 0 | 0.000 | 2.435 | 0.597 | 8.476 |
| x q10 hint tied | 5 | 0 | 0 | 0.000 | 2.461 | 0.591 | 8.496 |
| x q6 lru missing | 5 | 40960 | 24576 | 0.054 | 2.692 | 0.660 | 8.996 |
| x q6 queue missing | 5 | 32768 | 16384 | 0.040 | 2.598 | 0.637 | 8.844 |
| x q6 hint correct | 5 | 16384 | 0 | 0.015 | 2.498 | 0.636 | 8.663 |
| x q6 hint missing | 5 | 32768 | 16384 | 0.040 | 2.663 | 0.650 | 8.826 |
| x q6 hint wrong | 5 | 32768 | 16384 | 0.040 | 2.646 | 0.666 | 8.886 |
| x q6 hint stale | 5 | 32768 | 16384 | 0.040 | 2.610 | 0.644 | 8.882 |
| x q6 hint tied | 5 | 40960 | 24576 | 0.064 | 2.739 | 0.663 | 9.108 |
| x q4 lru missing | 5 | 65536 | 32768 | 0.082 | 2.710 | 0.643 | 9.247 |
| x q4 queue missing | 5 | 65536 | 32768 | 0.081 | 2.710 | 0.645 | 9.162 |
| x q4 hint correct | 5 | 57344 | 24576 | 0.069 | 2.680 | 0.671 | 9.039 |
| x q4 hint missing | 5 | 65536 | 32768 | 0.084 | 2.744 | 0.638 | 9.273 |
| x q4 hint wrong | 5 | 65536 | 32768 | 0.114 | 2.807 | 0.650 | 9.680 |
| x q4 hint stale | 5 | 65536 | 32768 | 0.086 | 2.799 | 0.684 | 9.363 |
| x q4 hint tied | 5 | 65536 | 32768 | 0.084 | 2.739 | 0.640 | 9.268 |
| c q10 lru missing | 5 | 0 | 0 | 0.000 | 2.437 | 0.596 | 8.597 |
| c q10 queue missing | 5 | 0 | 0 | 0.000 | 2.419 | 0.577 | 8.498 |
| c q10 hint correct | 5 | 0 | 0 | 0.000 | 2.405 | 0.568 | 8.403 |
| c q10 hint missing | 5 | 0 | 0 | 0.000 | 2.440 | 0.588 | 8.543 |
| c q10 hint wrong | 5 | 0 | 0 | 0.000 | 2.437 | 0.581 | 8.562 |
| c q10 hint stale | 5 | 0 | 0 | 0.000 | 2.488 | 0.588 | 8.714 |
| c q10 hint tied | 5 | 0 | 0 | 0.000 | 2.420 | 0.573 | 8.507 |
| c q6 lru missing | 5 | 16384 | 0 | 0.017 | 2.621 | 0.701 | 9.012 |
| c q6 queue missing | 5 | 16384 | 0 | 0.016 | 2.575 | 0.678 | 8.986 |
| c q6 hint correct | 5 | 16384 | 0 | 0.018 | 2.594 | 0.680 | 8.918 |
| c q6 hint missing | 5 | 16384 | 0 | 0.017 | 2.571 | 0.683 | 8.934 |
| c q6 hint wrong | 5 | 32768 | 16384 | 0.046 | 2.692 | 0.683 | 9.110 |
| c q6 hint stale | 5 | 16384 | 0 | 0.017 | 2.582 | 0.669 | 8.963 |
| c q6 hint tied | 5 | 32768 | 16384 | 0.054 | 2.734 | 0.675 | 9.030 |
| c q4 lru missing | 5 | 49152 | 16384 | 0.060 | 2.646 | 0.651 | 9.032 |
| c q4 queue missing | 5 | 49152 | 16384 | 0.059 | 2.654 | 0.651 | 9.150 |
| c q4 hint correct | 5 | 57344 | 24576 | 0.070 | 2.689 | 0.668 | 9.109 |
| c q4 hint missing | 5 | 49152 | 16384 | 0.060 | 2.610 | 0.657 | 8.908 |
| c q4 hint wrong | 5 | 49152 | 16384 | 0.059 | 2.620 | 0.664 | 9.063 |
| c q4 hint stale | 5 | 49152 | 16384 | 0.059 | 2.657 | 0.666 | 9.184 |
| c q4 hint tied | 5 | 57344 | 24576 | 0.074 | 2.720 | 0.650 | 9.266 |
