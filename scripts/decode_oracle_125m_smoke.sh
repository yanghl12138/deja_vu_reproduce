#!/usr/bin/env bash
set -euo pipefail

uv run python experiments/decode_sparsity/run_decode_sparsity.py \
  --model opt-125m \
  --dataset wikitext \
  --split validation \
  --prompt-len 16 \
  --decode-len 4 \
  --num-sequences 1 \
  --batch-size 1 \
  --device cpu \
  --dtype float32 \
  --kinds mlp \
  --mlp-keep-frac 1.0 \
  --output-dir outputs/decode_sparsity_smoke/oracle_opt-125m_keep1
