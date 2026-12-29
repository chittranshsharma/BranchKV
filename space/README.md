---
title: BranchKV
emoji: 🌿
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.12.0
python_version: "3.12"
app_file: app.py
models:
  - Qwen/Qwen2.5-Coder-1.5B-Instruct
short_description: Fork a Qwen prompt and inspect shared CUDA pages in 3D.
---

# BranchKV

This Space runs the [BranchKV engine](https://github.com/chittranshsharma/BranchKV) on a shared ZeroGPU worker. Supply one prompt and two instructions. Full prefix pages are shared, while each child writes to a private tail. Click a page to inspect its owners.

Inputs go to Hugging Face. Use non-sensitive examples. Each job gets its own cache and generates at most 64 tokens per branch. Availability depends on the GPU queue and your daily quota. Outputs may be incorrect. Generated code is displayed as text and never executed.

[Browser-only playground](https://chittranshsharma.github.io/BranchKV/?play=1&fork=1) · [Source and tests](https://github.com/chittranshsharma/BranchKV)
