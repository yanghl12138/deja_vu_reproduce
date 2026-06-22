#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-opt-1.3b}"
PREDICTOR_DIR="${PREDICTOR_DIR:-outputs/predictors_attn_c4_1024_epochs10/${MODEL}}"
ATTN_KEEP="${ATTN_KEEP:-0.50}"
PROMPT_LEN="${PROMPT_LEN:-256}"
DECODE_LEN="${DECODE_LEN:-64}"
NUM_SEQUENCES="${NUM_SEQUENCES:-64}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/decode_sparsity/predictor_${MODEL}_attn_keep_${ATTN_KEEP//./p}}"

uv run python experiments/decode_sparsity/run_decode_sparsity.py \
  --model "$MODEL" \
  --predictor-dir "$PREDICTOR_DIR" \
  --eval-predictor \
  --dataset c4 \
  --split validation \
  --prompt-len "$PROMPT_LEN" \
  --decode-len "$DECODE_LEN" \
  --num-sequences "$NUM_SEQUENCES" \
  --batch-size 1 \
  --device cuda \
  --dtype float16 \
  --kinds attn \
  --layer-start 1 \
  --layer-end 24 \
  --attn-keep-frac "$ATTN_KEEP" \
  --output-dir "$OUTPUT_DIR"
