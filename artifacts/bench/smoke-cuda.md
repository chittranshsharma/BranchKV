# BranchKV · smoke · cuda

**ok** · Qwen/Qwen2.5-Coder-1.5B-Instruct · torch.bfloat16 · NVIDIA GeForce RTX 3060

`python -m branchkv benchmark --suite smoke --backend cuda`

[Manifest and samples](smoke-cuda.json) · [CSV](smoke-cuda.csv) · [Trace](smoke-cuda.jsonl) (gather 31)

Max absolute error is over all teacher-forced positions. Greedy IDs are checked separately.

| Case | n | max_abs | top1_disagreements | greedy_equal | first_page_exact | restored_bytes |
|---|---:|---:|---:|---:|---:|---:|
| gather 31 | 1 | 0.188 | 0 | True | True | 917504 |
| triton 31 | 1 | 0.250 | 0 | True | True | 917504 |
