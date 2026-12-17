#!/usr/bin/env bash
# Start the prototype from the repository root:  ./prototype/run.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
exec uvicorn prototype.backend.app:app --host 127.0.0.1 --port "${PORT:-8000}"
