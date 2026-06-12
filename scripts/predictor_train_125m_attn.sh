#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

for layer in $(seq 0 11); do
  uv run python experiments/predictor/train_predictor.py \
    --kind attn \
    --model opt-125m \
    --layer "${layer}" \
    --data-dir outputs/predictor_data/opt-125m/wikitext_train \
    --rank 1000 \
    --epochs 5 \
    --batch-size 512 \
    --lr 1e-4 \
    --attn-keep-frac 0.50 \
    --output-dir outputs/predictors/opt-125m
done
