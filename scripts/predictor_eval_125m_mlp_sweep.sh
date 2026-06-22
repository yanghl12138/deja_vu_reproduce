#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

for keep_frac in 0.10 0.20 0.30 0.40 0.50; do
  tag="${keep_frac/./p}"
  uv run python experiments/predictor/eval_predictor.py \
    --model opt-125m \
    --predictor-dir outputs/predictors/opt-125m \
    --dataset wikitext \
    --split validation \
    --seq-len 256 \
    --num-sequences 64 \
    --batch-size 1 \
    --device cuda \
    --dtype float16 \
    --kinds mlp \
    --mlp-keep-frac "${keep_frac}" \
    --output-dir "outputs/predictor_eval/opt-125m_mlp_keep_${tag}"
done
