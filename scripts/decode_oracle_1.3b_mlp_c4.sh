#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-opt-1.3b}"
MLP_KEEP="${MLP_KEEP:-0.20}"
PROMPT_LEN="${PROMPT_LEN:-256}"
DECODE_LEN="${DECODE_LEN:-64}"
NUM_SEQUENCES="${NUM_SEQUENCES:-64}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/decode_sparsity/oracle_${MODEL}_mlp_keep_${MLP_KEEP//./p}}"

uv run python experiments/decode_sparsity/run_decode_sparsity.py \
  --model "$MODEL" \
  --dataset c4 \
  --split validation \
  --prompt-len "$PROMPT_LEN" \
  --decode-len "$DECODE_LEN" \
  --num-sequences "$NUM_SEQUENCES" \
  --batch-size 1 \
  --device cuda \
  --dtype float16 \
  --kinds mlp \
  --mlp-keep-frac "$MLP_KEEP" \
  --output-dir "$OUTPUT_DIR"
