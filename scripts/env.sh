#!/usr/bin/env bash
# Source this from the repository root inside Ubuntu.
export BKV="${BKV:-$HOME/.local/share/branchkv/runtime}"
export UV_PROJECT_ENVIRONMENT="$BKV/venv" UV_CACHE_DIR="$BKV/uv"
export BRANCHKV_MODEL="$BKV/model" HF_HOME="$BKV/hf" TRITON_HOME="$BKV/triton"
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=2
