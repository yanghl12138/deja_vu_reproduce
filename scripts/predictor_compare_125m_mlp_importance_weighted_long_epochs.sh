#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python - <<'PY'
import csv
import json
from pathlib import Path

runs = [
    {
        "run": "importance_weighted_5ep",
        "epochs": 5,
        "summary": Path("outputs/predictor_eval_mlp_importance_weighted/opt-125m_mlp/summary.json"),
    },
    {
        "run": "importance_weighted_20ep",
        "epochs": 20,
        "summary": Path("outputs/predictor_eval_mlp_importance_weighted_epoch20/opt-125m_mlp/summary.json"),
    },
    {
        "run": "importance_weighted_50ep",
        "epochs": 50,
        "summary": Path("outputs/predictor_eval_mlp_importance_weighted_epoch50/opt-125m_mlp/summary.json"),
    },
    {
        "run": "importance_weighted_100ep",
        "epochs": 100,
        "summary": Path("outputs/predictor_eval_mlp_importance_weighted_epoch100/opt-125m_mlp/summary.json"),
    },
]

missing = [str(run["summary"]) for run in runs if not run["summary"].exists()]
if missing:
    raise FileNotFoundError("Missing eval summaries:\n" + "\n".join(missing))

output_path = Path("outputs/predictor_eval_mlp_importance_weighted/opt-125m_importance_weighted_long_epochs_compare.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)
fieldnames = [
    "run",
    "epochs",
    "model",
    "dataset",
    "split",
    "seq_len",
    "num_sequences",
    "mlp_keep_frac",
    "oracle_loss_delta",
    "oracle_ppl_ratio",
    "predictor_loss_delta",
    "predictor_ppl_ratio",
    "predictor_top1_agreement",
    "mean_recall_at_k",
    "mean_predictor_coverage",
    "mean_coverage_recall",
    "predictor_kl_dense_to_sparse",
    "predictor_logit_mse",
]

rows = []
for run in runs:
    summary = json.loads(run["summary"].read_text())
    result = summary["result"]
    means = summary["layer_metric_means"]
    rows.append(
        {
            "run": run["run"],
            "epochs": run["epochs"],
            "model": result["model"],
            "dataset": result["dataset"],
            "split": result["split"],
            "seq_len": result["seq_len"],
            "num_sequences": result["num_sequences"],
            "mlp_keep_frac": result["mlp_keep_frac"],
            "oracle_loss_delta": result["oracle_loss_delta"],
            "oracle_ppl_ratio": result["oracle_ppl_ratio"],
            "predictor_loss_delta": result["predictor_loss_delta"],
            "predictor_ppl_ratio": result["predictor_ppl_ratio"],
            "predictor_top1_agreement": result["predictor_top1_agreement"],
            "mean_recall_at_k": means["recall_at_k"],
            "mean_predictor_coverage": means["predictor_coverage"],
            "mean_coverage_recall": means["coverage_recall"],
            "predictor_kl_dense_to_sparse": result["predictor_kl_dense_to_sparse"],
            "predictor_logit_mse": result["predictor_logit_mse"],
        }
    )

with output_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(output_path)
for row in rows:
    print(
        row["run"],
        "loss_delta=", row["predictor_loss_delta"],
        "ppl_ratio=", row["predictor_ppl_ratio"],
        "top1=", row["predictor_top1_agreement"],
        "recall=", row["mean_recall_at_k"],
        "coverage_recall=", row["mean_coverage_recall"],
    )
PY
