#!/usr/bin/env bash
set -euo pipefail

MODEL="opt-1.3b"
PREDICTOR_DIR="outputs/predictors_attn_cross_layer_c4_1024_epochs10/${MODEL}"
OUTPUT_ROOT="outputs/predictor_eval_attn_cross_layer_c4_1024_epochs10/cross_layer_${MODEL}"

for KEEP in 0.25 0.30 0.50; do
  KEEP_TAG="${KEEP/./p}"
  uv run python experiments/predictor/eval_predictor.py \
    --model "${MODEL}" \
    --predictor-dir "${PREDICTOR_DIR}" \
    --dataset c4 \
    --split validation \
    --seq-len 256 \
    --num-sequences 64 \
    --batch-size 1 \
    --device cuda \
    --dtype float16 \
    --kinds attn \
    --layer-start 1 \
    --layer-end 24 \
    --attn-keep-frac "${KEEP}" \
    --output-dir "${OUTPUT_ROOT}_keep_${KEEP_TAG}"
done
