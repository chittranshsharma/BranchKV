#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
source scripts/env.sh
if [ ! -x "$UV_PROJECT_ENVIRONMENT/bin/python" ] || [ ! -f web/dist/index.html ]; then
    echo "Run the setup and viewer build in README.md first." >&2
    exit 1
fi
exec python -m branchkv serve "$@"
