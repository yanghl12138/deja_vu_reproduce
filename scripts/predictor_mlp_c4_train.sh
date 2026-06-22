#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

model="${1:-opt-125m}"
num_sequences="${2:-512}"
epochs="${3:-5}"
rank="${RANK:-1000}"
batch_size="${BATCH_SIZE:-512}"
lr="${LR:-1e-4}"
keep_frac="${MLP_KEEP_FRAC:-0.10}"
device="${DEVICE:-cuda}"
data_dir="${DATA_DIR:-outputs/predictor_data/${model}/c4_train_${num_sequences}}"
output_dir="${OUTPUT_DIR:-outputs/predictors_c4_${num_sequences}/${model}}"
log_dir="${LOG_DIR:-${output_dir}/mlp/logs}"

case "${model}" in
  opt-125m) layers=12 ;;
  opt-350m|opt-1.3b) layers=24 ;;
  opt-6.7b) layers=32 ;;
  *)
    echo "Unsupported model ${model}; add its layer count to $0" >&2
    exit 1
    ;;
esac

start_layer="${START_LAYER:-0}"
end_layer="${END_LAYER:-$((layers - 1))}"
if (( start_layer < 0 || end_layer >= layers || start_layer > end_layer )); then
  echo "Invalid layer range ${start_layer}-${end_layer} for ${model} with ${layers} layers" >&2
  exit 1
fi

for layer in $(seq "${start_layer}" "${end_layer}"); do
  uv run python experiments/predictor/train_predictor.py \
    --kind mlp \
    --model "${model}" \
    --layer "${layer}" \
    --data-dir "${data_dir}" \
    --rank "${rank}" \
    --epochs "${epochs}" \
    --batch-size "${batch_size}" \
    --lr "${lr}" \
    --mlp-keep-frac "${keep_frac}" \
    --device "${device}" \
    --output-dir "${output_dir}" \
    --log-dir "${log_dir}" \
    --run-name "${model}_mlp_c4_${num_sequences}_layer_${layer}_epochs_${epochs}"
done
