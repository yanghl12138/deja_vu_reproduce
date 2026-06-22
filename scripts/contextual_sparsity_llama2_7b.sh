#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-/home/yang/models/Llama-2-7b-chat-hf}"
SEQ_LEN="${SEQ_LEN:-256}"
NUM_SEQUENCES="${NUM_SEQUENCES:-64}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/contextual_sparsity_llama2}"
MLP_KEEP_FRACS="${MLP_KEEP_FRACS:-0.20 0.30 0.50 1.0}"
ATTN_KEEP_FRACS="${ATTN_KEEP_FRACS:-0.50 0.75 1.0}"

read -r -a MLP_KEEP_FRAC_ARGS <<< "$MLP_KEEP_FRACS"
read -r -a ATTN_KEEP_FRAC_ARGS <<< "$ATTN_KEEP_FRACS"

uv run python experiments/contextual_sparsity/run_oracle_sparsity.py \
  --models "$MODEL" \
  --dataset wikitext \
  --split validation \
  --seq-len "$SEQ_LEN" \
  --num-sequences "$NUM_SEQUENCES" \
  --batch-size 1 \
  --mode both \
  --mlp-keep-fracs "${MLP_KEEP_FRAC_ARGS[@]}" \
  --attn-keep-fracs "${ATTN_KEEP_FRAC_ARGS[@]}" \
  --device cuda \
  --dtype float16 \
  --output-dir "$OUTPUT_DIR"
