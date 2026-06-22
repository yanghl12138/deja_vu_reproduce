#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-/home/yang/models/Llama-2-7b-chat-hf}"
PREDICTOR_DIR="${PREDICTOR_DIR:-outputs/predictors_llama2_7b_mlp_importance_weighted/Llama-2-7b-chat-hf}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/predictor_eval_llama2_7b_mlp_importance_weighted/Llama-2-7b-chat-hf}"
SEQ_LEN="${SEQ_LEN:-256}"
NUM_SEQUENCES="${NUM_SEQUENCES:-64}"
BATCH_SIZE="${BATCH_SIZE:-1}"
C4_SHARDS="${C4_SHARDS:-1}"
MLP_KEEP_FRAC="${MLP_KEEP_FRAC:-0.30}"
LAYER_START="${LAYER_START:-0}"
LAYER_END="${LAYER_END:-32}"
DEVICE="${DEVICE:-cuda}"
DTYPE="${DTYPE:-float16}"

uv --cache-dir /tmp/uv-cache run python experiments/predictor/eval_predictor.py \
  --model "$MODEL" \
  --predictor-dir "$PREDICTOR_DIR" \
  --dataset c4 \
  --split validation \
  --seq-len "$SEQ_LEN" \
  --num-sequences "$NUM_SEQUENCES" \
  --batch-size "$BATCH_SIZE" \
  --c4-shards "$C4_SHARDS" \
  --device "$DEVICE" \
  --dtype "$DTYPE" \
  --kinds mlp \
  --layer-start "$LAYER_START" \
  --layer-end "$LAYER_END" \
  --mlp-keep-frac "$MLP_KEEP_FRAC" \
  --attn-keep-frac 1.0 \
  --output-dir "$OUTPUT_DIR"
