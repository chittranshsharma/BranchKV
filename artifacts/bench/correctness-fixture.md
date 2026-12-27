# BranchKV · correctness · fixture

**ok** · Qwen2 byte fixture · torch.float32 · CPU

`python -m branchkv benchmark --suite correctness --backend fixture`

[Manifest and samples](correctness-fixture.json) · [CSV](correctness-fixture.csv) · [Trace](correctness-fixture.jsonl) (gather 31)

Max absolute error is over all teacher-forced positions. Greedy IDs are checked separately.

| Case | n | max_abs | top1_disagreements | greedy_equal | first_page_exact | restored_bytes |
|---|---:|---:|---:|---:|---:|---:|
| gather 31 | 1 | 0.000 | 0 | True | True | 49152 |
| gather 257 | 1 | 0.000 | 0 | True | True | 139264 |

Excluded 1 entries. Full list in JSON.
- The CPU fixture cannot exercise CUDA kernels.
