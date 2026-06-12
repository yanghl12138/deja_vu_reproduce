#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python experiments/contextual_sparsity/run_oracle_sparsity.py \
  --models opt-350m \
  --dataset wikitext \
  --split validation \
  --seq-len 256 \
  --num-sequences 64 \
  --batch-size 1 \
  --device cuda \
  --dtype float16 \
  --output-dir outputs/contextual_sparsity_350m
