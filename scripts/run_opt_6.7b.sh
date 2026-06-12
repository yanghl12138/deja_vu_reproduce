#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python experiments/contextual_sparsity/run_oracle_sparsity.py \
  --models opt-6.7b \
  --dataset wikitext \
  --split validation \
  --seq-len 128 \
  --num-sequences 32 \
  --batch-size 1 \
  --device cuda \
  --dtype float16 \
  --output-dir outputs/contextual_sparsity_6.7b
