#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-/home/yang/models/Meta-Llama-3-8B}"
SEQ_LEN="${SEQ_LEN:-256}"
NUM_SEQUENCES="${NUM_SEQUENCES:-64}"
QUERY_KEEP_FRAC="${QUERY_KEEP_FRAC:-0.75}"
KV_KEEP_FRAC="${KV_KEEP_FRAC:-0.75}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/gqa_overlap_keep075}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/tmp/hf-datasets-cache}"

uv --cache-dir /tmp/uv-cache run python experiments/component_sparsity/analyze_gqa_overlap.py \
  --model "$MODEL" \
  --dataset wikitext \
  --split validation \
  --seq-len "$SEQ_LEN" \
  --num-sequences "$NUM_SEQUENCES" \
  --batch-size 1 \
  --query-keep-frac "$QUERY_KEEP_FRAC" \
  --kv-keep-frac "$KV_KEEP_FRAC" \
  --device cuda \
  --dtype float16 \
  --output-dir "$OUTPUT_DIR"
