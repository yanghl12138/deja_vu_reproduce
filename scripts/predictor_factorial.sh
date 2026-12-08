#!/usr/bin/env bash
# Versioned, explicit entry. `plan`/`pools` are CPU-only; this script does not
# grant GPU ownership. Only the assigned gpu-runner sets FACTORIAL_GPU_OWNER.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$ROOT"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
exec uv run python experiments/predictor/factorial.py "$@"
