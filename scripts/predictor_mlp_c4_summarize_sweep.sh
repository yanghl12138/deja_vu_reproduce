#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

model="${1:-opt-125m}"
num_sequences="${2:-512}"
output_root="${OUTPUT_ROOT:-outputs/predictor_eval_c4_${num_sequences}}"
keep_fracs="${KEEP_FRACS:-0.10 0.20 0.30 0.40 0.50}"
summary_path="${output_root}/${model}_mlp_keep_sweep.csv"

uv run python - "${model}" "${output_root}" "${summary_path}" ${keep_fracs} <<'PY'
import csv
import sys
from pathlib import Path

model = sys.argv[1]
output_root = Path(sys.argv[2])
summary_path = Path(sys.argv[3])
keep_fracs = sys.argv[4:]

fields = [
    "model",
    "dataset",
    "split",
    "seq_len",
    "num_sequences",
    "mlp_keep_frac",
    "oracle_loss_delta",
    "oracle_ppl_ratio",
    "oracle_top1_agreement",
    "predictor_loss_delta",
    "predictor_ppl_ratio",
    "predictor_top1_agreement",
    "predictor_kl_dense_to_sparse",
    "predictor_logit_mse",
]
rows = []
for keep_frac in keep_fracs:
    tag = keep_frac.replace(".", "p")
    result_path = output_root / f"{model}_mlp_keep_{tag}" / "results.csv"
    with result_path.open(newline="") as f:
        row = next(csv.DictReader(f))
    rows.append({field: row[field] for field in fields})

summary_path.parent.mkdir(parents=True, exist_ok=True)
with summary_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print(summary_path)
for row in rows:
    print(
        row["mlp_keep_frac"],
        "oracle_delta=", row["oracle_loss_delta"],
        "predictor_delta=", row["predictor_loss_delta"],
        "predictor_ppl_ratio=", row["predictor_ppl_ratio"],
        "predictor_top1=", row["predictor_top1_agreement"],
    )
PY
