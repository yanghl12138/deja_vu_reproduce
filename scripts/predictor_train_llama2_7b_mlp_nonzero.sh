#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-/home/yang/models/Llama-2-7b-chat-hf}"
DATA_DIR="${DATA_DIR:-outputs/predictor_data/Llama-2-7b-chat-hf/c4_train_256}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/predictors_llama2_7b_mlp_nonzero/Llama-2-7b-chat-hf}"
LAYERS="${LAYERS:-32}"
RANK="${RANK:-1000}"
EPOCHS="${EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-512}"
LR="${LR:-1e-4}"
MLP_KEEP_FRAC="${MLP_KEEP_FRAC:-0.30}"
DEVICE="${DEVICE:-cuda}"
SELECTION_METRIC="${SELECTION_METRIC:-recall_at_k}"

for layer in $(seq 0 "$((LAYERS - 1))"); do
  uv --cache-dir /tmp/uv-cache run python experiments/predictor/train_predictor.py \
    --kind mlp \
    --model "$MODEL" \
    --layer "$layer" \
    --data-dir "$DATA_DIR" \
    --rank "$RANK" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --lr "$LR" \
    --mlp-keep-frac "$MLP_KEEP_FRAC" \
    --mlp-label-strategy nonzero \
    --selection-metric "$SELECTION_METRIC" \
    --device "$DEVICE" \
    --output-dir "$OUTPUT_DIR" \
    --log-dir "$OUTPUT_DIR/mlp/logs" \
    --run-name "llama2_7b_mlp_nonzero_layer_${layer}_epochs${EPOCHS}"
done
