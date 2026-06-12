#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python experiments/predictor/collect_data.py \
  --model opt-125m \
  --dataset wikitext \
  --split train \
  --seq-len 256 \
  --num-sequences 64 \
  --batch-size 1 \
  --device cuda \
  --dtype bfloat16 \
  --output-dir outputs/predictor_data/opt-125m/wikitext_train
