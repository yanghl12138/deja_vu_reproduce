#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python experiments/contextual_sparsity/run_oracle_sparsity.py \
  --models opt-125m \
  --dataset wikitext \
  --seq-len 64 \
  --num-sequences 2 \
  --batch-size 1 \
  --device cpu \
  --dtype float32 \
  --mlp-keep-fracs 1.0 \
  --attn-keep-fracs 1.0 \
  --output-dir outputs/contextual_sparsity_smoke
