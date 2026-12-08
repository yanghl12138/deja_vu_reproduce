#!/usr/bin/env bash
# Durable positive-only collection; logs and timing stay outside the initially empty run directory.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="$ROOT/outputs/decode_temporal_frequency/opt-1.3b_c4_128_20261105"
LOG="$OUT.log"
TIME="$OUT.time.txt"
if [[ -e "$OUT" || -e "$LOG" || -e "$TIME" ]]; then
  printf 'Refusing to overwrite run: %s\n' "$OUT" >&2
  exit 1
fi
mkdir -p "$ROOT/outputs/decode_temporal_frequency"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
set +e
/usr/bin/time -o "$TIME" -v uv run --no-sync python -u experiments/decode_sparsity/run_temporal_locality.py \
  --model opt-1.3b --dataset c4 --split validation --c4-shards 1 \
  --prompt-len 256 --decode-len 128 --num-sequences 128 --batch-size 1 \
  --device cuda --dtype float16 --kinds mlp --selection-modes positive_only \
  --frequency-windows 1 2 4 8 16 128 --seed 42 --output-dir "$OUT" > "$LOG" 2>&1
status=$?
printf '%s\n' "$status" > "$OUT.exit_code"
exit "$status"
