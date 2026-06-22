#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python - <<'PY'
import csv
import json
from pathlib import Path

runs = [
    {
        "run": "nonzero_5ep",
        "label_strategy": "nonzero",
        "loss_type": "pos_weighted_bce",
        "selection_metric": "recall_at_k",
        "epochs": 5,
        "summary": Path("outputs/predictor_eval/opt-125m_mlp/summary.json"),
    },
    {
        "run": "topk_5ep_recall",
        "label_strategy": "topk",
        "loss_type": "pos_weighted_bce",
        "selection_metric": "recall_at_k",
        "epochs": 5,
        "summary": Path("outputs/predictor_eval_mlp_topk/opt-125m_mlp/summary.json"),
    },
    {
        "run": "topk_5ep_coverage",
        "label_strategy": "topk",
        "loss_type": "pos_weighted_bce",
        "selection_metric": "coverage_recall",
        "epochs": 5,
        "summary": Path("outputs/predictor_eval_mlp_topk_coverage/opt-125m_mlp/summary.json"),
    },
    {
        "run": "importance_weighted_5ep",
        "label_strategy": "topk",
        "loss_type": "importance_weighted_bce",
        "selection_metric": "coverage_recall",
        "epochs": 5,
        "summary": Path("outputs/predictor_eval_mlp_importance_weighted/opt-125m_mlp/summary.json"),
    },
    {
        "run": "topk_20ep_recall",
        "label_strategy": "topk",
        "loss_type": "pos_weighted_bce",
        "selection_metric": "recall_at_k",
        "epochs": 20,
        "summary": Path("outputs/predictor_eval_mlp_topk_epoch20/opt-125m_mlp/summary.json"),
    },
    {
        "run": "topk_20ep_coverage",
        "label_strategy": "topk",
        "loss_type": "pos_weighted_bce",
        "selection_metric": "coverage_recall",
        "epochs": 20,
        "summary": Path("outputs/predictor_eval_mlp_topk_coverage_epoch20/opt-125m_mlp/summary.json"),
    },
    {
        "run": "importance_weighted_20ep",
        "label_strategy": "topk",
        "loss_type": "importance_weighted_bce",
        "selection_metric": "coverage_recall",
        "epochs": 20,
        "summary": Path("outputs/predictor_eval_mlp_importance_weighted_epoch20/opt-125m_mlp/summary.json"),
    },
]

missing = [str(run["summary"]) for run in runs if not run["summary"].exists()]
if missing:
    raise FileNotFoundError("Missing eval summaries:\n" + "\n".join(missing))

output_path = Path("outputs/predictor_eval_mlp_importance_weighted/opt-125m_importance_weighted_bce_compare.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)
fieldnames = [
    "run",
    "label_strategy",
    "loss_type",
    "selection_metric",
    "epochs",
    "model",
    "dataset",
    "split",
    "seq_len",
    "num_sequences",
    "mlp_keep_frac",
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
            "label_strategy": run["label_strategy"],
            "loss_type": run["loss_type"],
            "selection_metric": run["selection_metric"],
            "epochs": run["epochs"],
            "model": result["model"],
            "dataset": result["dataset"],
            "split": result["split"],
            "seq_len": result["seq_len"],
            "num_sequences": result["num_sequences"],
            "mlp_keep_frac": result["mlp_keep_frac"],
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
        "recall=", row["mean_recall_at_k"],
        "coverage_recall=", row["mean_coverage_recall"],
    )
PY
