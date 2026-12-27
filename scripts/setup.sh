#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
source scripts/env.sh
uv sync --locked --python 3.11
if [[ ${1:-} == cuda ]]; then
    bash scripts/weights.sh
fi
python -m branchkv doctor
