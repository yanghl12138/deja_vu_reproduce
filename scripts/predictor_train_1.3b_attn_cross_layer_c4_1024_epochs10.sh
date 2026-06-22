#!/usr/bin/env bash
set -euo pipefail

MODEL="opt-1.3b"
DATA_DIR="outputs/predictor_data/${MODEL}/c4_train_1024"
OUTPUT_DIR="outputs/predictors_attn_cross_layer_c4_1024_epochs10/${MODEL}"
FORCE="${FORCE:-0}"

for LAYER in $(seq 1 23); do
  FEATURE_LAYER=$((LAYER - 1))
  CHECKPOINT="${OUTPUT_DIR}/attn/layer_${LAYER}.pt"
  if [[ "${FORCE}" != "1" && -f "${CHECKPOINT}" ]]; then
    echo "Skipping existing ${CHECKPOINT}"
    continue
  fi

  uv run python experiments/predictor/train_predictor.py \
    --kind attn \
    --model "${MODEL}" \
    --layer "${LAYER}" \
    --feature-kind attn \
    --feature-layer "${FEATURE_LAYER}" \
    --data-dir "${DATA_DIR}" \
    --rank 1000 \
    --epochs 10 \
    --batch-size 512 \
    --lr 1e-4 \
    --attn-keep-frac 0.50 \
    --loss-type pos_weighted_bce \
    --selection-metric recall_at_k \
    --split-unit sequence \
    --device cuda \
    --output-dir "${OUTPUT_DIR}" \
    --run-name "${MODEL}_attn_cross_layer_c4_1024_target_${LAYER}_from_attn_${FEATURE_LAYER}_epochs_10"
done
