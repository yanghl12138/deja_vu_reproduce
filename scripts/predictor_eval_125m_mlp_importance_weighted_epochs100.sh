#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python experiments/predictor/eval_predictor.py \
  --model opt-125m \
  --predictor-dir outputs/predictors_mlp_importance_weighted_epoch100/opt-125m \
  --dataset wikitext \
  --split validation \
  --seq-len 256 \
  --num-sequences 64 \
  --batch-size 1 \
  --device cuda \
  --dtype float16 \
  --kinds mlp \
  --mlp-keep-frac 0.10 \
  --output-dir outputs/predictor_eval_mlp_importance_weighted_epoch100/opt-125m_mlp
