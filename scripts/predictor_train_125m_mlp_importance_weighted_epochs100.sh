#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

for layer in $(seq 0 11); do
  uv run python experiments/predictor/train_predictor.py \
    --kind mlp \
    --model opt-125m \
    --layer "${layer}" \
    --data-dir outputs/predictor_data/opt-125m/wikitext_train \
    --rank 1000 \
    --epochs 100 \
    --batch-size 512 \
    --lr 1e-4 \
    --mlp-keep-frac 0.10 \
    --mlp-label-strategy topk \
    --loss-type importance_weighted_bce \
    --selection-metric coverage_recall \
    --output-dir outputs/predictors_mlp_importance_weighted_epoch100/opt-125m \
    --log-dir outputs/predictors_mlp_importance_weighted_epoch100/opt-125m/mlp/logs \
    --run-name "opt-125m_mlp_importance_weighted_layer_${layer}_epochs100"
done
