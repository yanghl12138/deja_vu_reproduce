#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-/home/yang/models/Llama-2-7b-chat-hf}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/predictor_data/Llama-2-7b-chat-hf/c4_train_256}"
SEQ_LEN="${SEQ_LEN:-256}"
NUM_SEQUENCES="${NUM_SEQUENCES:-256}"
BATCH_SIZE="${BATCH_SIZE:-1}"
C4_SHARDS="${C4_SHARDS:-1}"
FLUSH_EVERY="${FLUSH_EVERY:-4}"
DEVICE="${DEVICE:-cuda}"
DTYPE="${DTYPE:-float16}"

uv --cache-dir /tmp/uv-cache run python experiments/predictor/collect_data.py \
  --model "$MODEL" \
  --dataset c4 \
  --split train \
  --seq-len "$SEQ_LEN" \
  --num-sequences "$NUM_SEQUENCES" \
  --batch-size "$BATCH_SIZE" \
  --c4-shards "$C4_SHARDS" \
  --device "$DEVICE" \
  --dtype "$DTYPE" \
  --collect-kinds mlp attn \
  --flush-every "$FLUSH_EVERY" \
  --output-dir "$OUTPUT_DIR"
