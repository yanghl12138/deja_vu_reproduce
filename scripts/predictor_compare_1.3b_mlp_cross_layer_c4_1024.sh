#!/usr/bin/env bash
set -euo pipefail

uv run python - <<'PY'
import csv
import json
from pathlib import Path

model = "opt-1.3b"
root = Path("outputs/predictor_eval_cross_layer_c4_1024_epochs10")
rows = []
for variant in ["same_layer", "cross_layer"]:
    for keep in ["0.10", "0.20", "0.30", "0.40", "0.50"]:
        keep_tag = keep.replace(".", "p")
        summary_path = root / f"{variant}_{model}_keep_{keep_tag}" / "summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(summary_path)
        summary = json.loads(summary_path.read_text())
        result = summary["result"]
        means = summary.get("layer_metric_means", {})
        rows.append(
            {
                "variant": variant,
                "model": model,
                "dataset": result["dataset"],
                "split": result["split"],
                "layer_start": result["layer_start"],
                "layer_end": result["layer_end"],
                "mlp_keep_frac": result["mlp_keep_frac"],
                "oracle_loss_delta": result["oracle_loss_delta"],
                "oracle_ppl_ratio": result["oracle_ppl_ratio"],
                "predictor_loss_delta": result["predictor_loss_delta"],
                "predictor_ppl_ratio": result["predictor_ppl_ratio"],
                "predictor_top1_agreement": result["predictor_top1_agreement"],
                "mean_recall_at_k": means.get("recall_at_k"),
                "mean_predictor_coverage": means.get("predictor_coverage"),
                "mean_coverage_recall": means.get("coverage_recall"),
            }
        )

out_path = root / f"{model}_mlp_same_vs_cross_layer_compare.csv"
out_path.parent.mkdir(parents=True, exist_ok=True)
with out_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(out_path)
for row in rows:
    print(
        row["variant"],
        "keep=", row["mlp_keep_frac"],
        "loss_delta=", row["predictor_loss_delta"],
        "ppl_ratio=", row["predictor_ppl_ratio"],
        "coverage_recall=", row["mean_coverage_recall"],
    )
PY
