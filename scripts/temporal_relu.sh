#!/usr/bin/env bash
# Run from the repository root; preserve a durable log and explicit exit status.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="$ROOT/outputs/decode_temporal_relu/opt-1.3b_c4_128_20261105"
mkdir -p "$OUT"
if [[ -e "$OUT/sequence_local_metrics.jsonl" || -e "$OUT/run.log" ]]; then
  printf 'Refusing to overwrite existing run: %s\n' "$OUT" >&2
  exit 1
fi
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
set +e
/usr/bin/time -v uv run --no-sync python -u experiments/decode_sparsity/run_temporal_locality.py \
  --model opt-1.3b --dataset c4 --split validation --c4-shards 1 \
  --prompt-len 256 --decode-len 128 --num-sequences 128 --batch-size 1 \
  --device cuda --dtype float16 --kinds mlp \
  --selection-modes post_relu_topk positive_only pre_relu_topk \
  --mlp-keep-fracs 0.05 0.10 0.20 0.30 --lags 1 2 4 8 16 \
  --shuffle-repeats 20 --seed 42 --output-dir "$OUT" > "$OUT/run.log" 2>&1
status=$?
printf '%s\n' "$status" > "$OUT/exit_code"
exit "$status"
