#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

model="${1:-opt-125m}"
num_sequences="${2:-512}"
seq_len="${SEQ_LEN:-256}"
eval_sequences="${EVAL_SEQUENCES:-64}"
batch_size="${BATCH_SIZE:-1}"
dtype="${DTYPE:-float16}"
c4_shards="${C4_SHARDS:-1}"
predictor_dir="${PREDICTOR_DIR:-outputs/predictors_c4_${num_sequences}/${model}}"
output_root="${OUTPUT_ROOT:-outputs/predictor_eval_c4_${num_sequences}}"
keep_fracs="${KEEP_FRACS:-0.10 0.20 0.30 0.40 0.50}"

for keep_frac in ${keep_fracs}; do
  tag="${keep_frac/./p}"
  uv run python experiments/predictor/eval_predictor.py \
    --model "${model}" \
    --predictor-dir "${predictor_dir}" \
    --dataset c4 \
    --split validation \
    --seq-len "${seq_len}" \
    --num-sequences "${eval_sequences}" \
    --batch-size "${batch_size}" \
    --device cuda \
    --dtype "${dtype}" \
    --c4-shards "${c4_shards}" \
    --kinds mlp \
    --mlp-keep-frac "${keep_frac}" \
    --output-dir "${output_root}/${model}_mlp_keep_${tag}"
done
