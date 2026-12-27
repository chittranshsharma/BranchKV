# BranchKV · correctness · cuda

**ok** · Qwen/Qwen2.5-Coder-1.5B-Instruct · torch.bfloat16 · NVIDIA GeForce RTX 3060

`python -m branchkv benchmark --suite correctness --backend cuda`

[Manifest and samples](correctness-cuda.json) · [CSV](correctness-cuda.csv) · [Trace](correctness-cuda.jsonl) (gather 31)

Max absolute error is over all teacher-forced positions. Greedy IDs are checked separately.

| Case | n | max_abs | top1_disagreements | greedy_equal | first_page_exact | restored_bytes |
|---|---:|---:|---:|---:|---:|---:|
| gather 31 | 1 | 0.219 | 0 | True | True | 2752512 |
| gather 257 | 1 | 0.180 | 0 | True | True | 7798784 |
| triton 31 | 1 | 0.250 | 0 | True | True | 2752512 |
| triton 257 | 1 | 0.188 | 0 | True | True | 7798784 |
