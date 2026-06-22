#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

model="${1:-opt-125m}"
num_sequences="${2:-512}"
seq_len="${SEQ_LEN:-256}"
batch_size="${BATCH_SIZE:-1}"
dtype="${DTYPE:-float16}"
c4_shards="${C4_SHARDS:-1}"
flush_every="${FLUSH_EVERY:-16}"
output_dir="${OUTPUT_DIR:-outputs/predictor_data/${model}/c4_train_${num_sequences}}"

uv run python experiments/predictor/collect_data.py \
  --model "${model}" \
  --dataset c4 \
  --split train \
  --seq-len "${seq_len}" \
  --num-sequences "${num_sequences}" \
  --batch-size "${batch_size}" \
  --device cuda \
  --dtype "${dtype}" \
  --c4-shards "${c4_shards}" \
  --flush-every "${flush_every}" \
  --collect-kinds mlp \
  --output-dir "${output_dir}"
