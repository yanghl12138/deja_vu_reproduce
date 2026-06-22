#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-/home/yang/models/Meta-Llama-3-8B}"
SEQ_LEN="${SEQ_LEN:-256}"
NUM_SEQUENCES="${NUM_SEQUENCES:-64}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/contextual_sparsity_llama3_8b_kv_group_attn}"
ATTN_KEEP_FRACS="${ATTN_KEEP_FRACS:-0.25 0.50 0.75 1.0}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/tmp/hf-datasets-cache}"

read -r -a ATTN_KEEP_FRAC_ARGS <<< "$ATTN_KEEP_FRACS"

uv --cache-dir /tmp/uv-cache run python experiments/contextual_sparsity/run_oracle_sparsity.py \
  --models "$MODEL" \
  --dataset wikitext \
  --split validation \
  --seq-len "$SEQ_LEN" \
  --num-sequences "$NUM_SEQUENCES" \
  --batch-size 1 \
  --mode attn \
  --attn-granularity kv_group \
  --attn-keep-fracs "${ATTN_KEEP_FRAC_ARGS[@]}" \
  --device cuda \
  --dtype float16 \
  --output-dir "$OUTPUT_DIR"
