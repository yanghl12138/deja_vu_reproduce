from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
PREDICTOR_DIR = Path(__file__).resolve().parent

from dataset import PredictorLayerDataset, labels_from_importance, load_paired_tensors, topk_mask  # noqa: E402


def _load_local_models_module():
    spec = importlib.util.spec_from_file_location("predictor_local_models", PREDICTOR_DIR / "models.py")
    if spec is None or spec.loader is None:
        raise ImportError("Could not load experiments/predictor/models.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


build_predictor = _load_local_models_module().build_predictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one DejaVu low-rank predictor layer.")
    parser.add_argument("--kind", choices=["mlp", "attn"], required=True)
    parser.add_argument("--model", default="opt-125m")
    parser.add_argument("--layer", type=int, required=True, help="Target layer whose sparsity labels are predicted.")
    parser.add_argument(
        "--feature-kind",
        choices=["mlp", "attn"],
        default=None,
        help="Feature source kind. Defaults to --kind for same-layer DejaVu predictor training.",
    )
    parser.add_argument(
        "--feature-layer",
        type=int,
        default=None,
        help="Feature source layer. Defaults to --layer for same-layer DejaVu predictor training.",
    )
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--rank", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--valid-ratio", type=float, default=0.05)
    parser.add_argument(
        "--split-unit",
        choices=["sequence", "token"],
        default="sequence",
        help="Validation split granularity. Use sequence to avoid adjacent-token train/val leakage.",
    )
    parser.add_argument("--mlp-keep-frac", type=float, default=0.10)
    parser.add_argument(
        "--mlp-label-strategy",
        choices=["nonzero", "topk"],
        default="nonzero",
        help="MLP labels: DejaVu-style nonzero activation labels or top-k importance labels.",
    )
    parser.add_argument("--attn-keep-frac", type=float, default=0.50)
    parser.add_argument(
        "--loss-type",
        choices=["pos_weighted_bce", "importance_weighted_bce"],
        default="pos_weighted_bce",
        help="Training objective. importance_weighted_bce weights elementwise BCE by normalized importance.",
    )
    parser.add_argument(
        "--importance-weight-max",
        type=float,
        default=10.0,
        help="Maximum elementwise importance weight before weighted averaging. Use <=0 to disable clipping.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default="outputs/predictors/opt-125m")
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Directory for per-epoch CSV/JSONL training logs. Defaults to <output-dir>/<kind>/logs.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional run name used in per-epoch log filenames.",
    )
    parser.add_argument(
        "--selection-metric",
        choices=["recall_at_k", "coverage_recall", "val_loss", "val_weighted_loss", "val_objective_loss"],
        default="recall_at_k",
        help="Metric used to choose layer_<idx>.pt and layer_<idx>_best.pt.",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def split_indices(n: int, valid_ratio: float, seed: int, group_size: int = 1) -> tuple[list[int], list[int]]:
    rng = random.Random(seed)
    if group_size <= 1:
        indices = list(range(n))
        rng.shuffle(indices)
        valid_n = max(1, int(round(n * valid_ratio)))
        if valid_n >= n and n > 1:
            valid_n = n - 1
        return indices[valid_n:], indices[:valid_n]

    groups = [list(range(start, min(start + group_size, n))) for start in range(0, n, group_size)]
    rng.shuffle(groups)
    valid_group_n = max(1, int(round(len(groups) * valid_ratio)))
    if valid_group_n >= len(groups) and len(groups) > 1:
        valid_group_n = len(groups) - 1
    valid_groups = groups[:valid_group_n]
    train_groups = groups[valid_group_n:]
    train_indices = [idx for group in train_groups for idx in group]
    valid_indices = [idx for group in valid_groups for idx in group]
    return train_indices, valid_indices


def selection_is_better(metric_name: str, current: float, best: float | None) -> bool:
    if best is None:
        return True
    if metric_name in {"val_loss", "val_weighted_loss", "val_objective_loss"}:
        return current < best
    return current > best


def copy_state_dict_to_cpu(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def prepare_csv_for_append(path: Path, fieldnames: list[str]) -> bool:
    if not path.exists():
        return True
    with path.open(newline="") as f:
        reader = csv.reader(f)
        existing = next(reader, None)
    if existing == fieldnames:
        return False
    backup = path.with_suffix(path.suffix + ".bak")
    counter = 1
    while backup.exists():
        backup = path.with_suffix(path.suffix + f".bak{counter}")
        counter += 1
    path.rename(backup)
    return True


def safe_name(value: str) -> str:
    return value.replace("/", "_").replace("\\", "_")


def importance_weight_tensor(importance: torch.Tensor, keep_frac: float, max_weight: float) -> torch.Tensor:
    oracle_mask = topk_mask(importance.detach(), keep_frac)
    selected_count = oracle_mask.sum(dim=-1, keepdim=True).clamp_min(1)
    selected_sum = importance.masked_fill(~oracle_mask, 0.0).sum(dim=-1, keepdim=True)
    topk_mean = (selected_sum / selected_count).clamp_min(1e-8)
    weights = 1.0 + (importance / topk_mean).clamp_min(0.0)
    if max_weight > 0:
        weights = weights.clamp(max=max_weight)
    return weights


def objective_bce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    importance: torch.Tensor,
    pos_weight: torch.Tensor,
    keep_frac: float,
    loss_type: str,
    importance_weight_max: float,
) -> torch.Tensor:
    if loss_type == "pos_weighted_bce":
        return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight, reduction="mean")
    if loss_type == "importance_weighted_bce":
        bce = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight, reduction="none")
        weights = importance_weight_tensor(importance, keep_frac, importance_weight_max)
        return (bce * weights).sum() / weights.sum().clamp_min(1e-8)
    raise ValueError(f"Unsupported loss type: {loss_type}")


@torch.no_grad()
def evaluate(
    model,
    loader,
    device: torch.device,
    kind: str,
    keep_frac: float,
    pos_weight=None,
    loss_type: str = "pos_weighted_bce",
    importance_weight_max: float = 10.0,
) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    weighted_loss_sum = 0.0
    objective_loss_sum = 0.0
    selected = 0.0
    oracle_total = 0.0
    pred_total = 0.0
    pred_importance = 0.0
    oracle_importance = 0.0
    total_importance = 0.0
    batches = 0

    for features, labels, importance in loader:
        features = features.to(device)
        labels = labels.to(device)
        importance = importance.to(device)
        logits = model(features)
        loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="mean")
        weighted_loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight, reduction="mean")
        objective_loss = objective_bce_loss(
            logits,
            labels,
            importance,
            pos_weight,
            keep_frac,
            loss_type,
            importance_weight_max,
        )
        loss_sum += loss.item()
        weighted_loss_sum += weighted_loss.item()
        objective_loss_sum += objective_loss.item()
        batches += 1

        pred_mask = topk_mask(logits.detach().cpu(), keep_frac).to(device)
        oracle_mask = topk_mask(importance.detach().cpu(), keep_frac).to(device)
        both = pred_mask & oracle_mask
        selected += both.sum().item()
        oracle_total += oracle_mask.sum().item()
        pred_total += pred_mask.sum().item()
        pred_importance += importance.masked_select(pred_mask).sum().item()
        oracle_importance += importance.masked_select(oracle_mask).sum().item()
        total_importance += importance.sum().item()

    return {
        "loss": loss_sum / max(1, batches),
        "weighted_loss": weighted_loss_sum / max(1, batches),
        "objective_loss": objective_loss_sum / max(1, batches),
        "recall_at_k": selected / oracle_total if oracle_total else 1.0,
        "precision_at_k": selected / pred_total if pred_total else 1.0,
        "predictor_coverage": pred_importance / total_importance if total_importance else 1.0,
        "oracle_coverage": oracle_importance / total_importance if total_importance else 1.0,
        "coverage_recall": pred_importance / oracle_importance if oracle_importance else 1.0,
    }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    keep_frac = args.mlp_keep_frac if args.kind == "mlp" else args.attn_keep_frac
    feature_kind = args.feature_kind or args.kind
    feature_layer = args.feature_layer if args.feature_layer is not None else args.layer
    features, importance, metadata = load_paired_tensors(
        args.data_dir,
        feature_layer=feature_layer,
        feature_kind=feature_kind,
        target_layer=args.layer,
        target_kind=args.kind,
    )
    labels = labels_from_importance(
        args.kind,
        importance,
        keep_frac,
        mlp_label_strategy=args.mlp_label_strategy,
    )

    dataset = PredictorLayerDataset(features, importance, labels)
    split_group_size = int(metadata.get("seq_len", 1)) if args.split_unit == "sequence" else 1
    train_idx, valid_idx = split_indices(len(dataset), args.valid_ratio, args.seed, group_size=split_group_size)
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(Subset(dataset, valid_idx), batch_size=args.batch_size, shuffle=False)

    input_dim = int(features.shape[-1])
    output_dim = int(labels.shape[-1])
    model = build_predictor(input_dim=input_dim, output_dim=output_dim, rank=args.rank).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    positive = labels.sum().item()
    negative = labels.numel() - positive
    pos_weight_value = min(100.0, negative / max(1.0, positive))
    pos_weight = torch.full((output_dim,), pos_weight_value, device=device)

    best_state = None
    best_metric = None
    best_metrics = None
    history: list[dict] = []
    output_root = Path(args.output_dir).expanduser().resolve() / args.kind
    output_root.mkdir(parents=True, exist_ok=True)
    log_root = Path(args.log_dir).expanduser().resolve() if args.log_dir else output_root / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    label_tag = args.mlp_label_strategy if args.kind == "mlp" else "topk"
    model_tag = safe_name(args.model)
    run_name = args.run_name or (
        f"{model_tag}_{args.kind}_{label_tag}_layer_{args.layer}_from_{feature_kind}_{feature_layer}_rank_{args.rank}_epochs_{args.epochs}"
    )
    epoch_log_csv = log_root / f"{run_name}.csv"
    epoch_log_jsonl = log_root / f"{run_name}.jsonl"
    if epoch_log_csv.exists():
        epoch_log_csv.unlink()
    if epoch_log_jsonl.exists():
        epoch_log_jsonl.unlink()

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        train_weighted_loss = 0.0
        train_objective_loss = 0.0
        steps = 0
        for batch_features, batch_labels, batch_importance in tqdm(train_loader, desc=f"epoch {epoch + 1}", leave=False):
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            batch_importance = batch_importance.to(device)
            logits = model(batch_features)
            unweighted_loss = F.binary_cross_entropy_with_logits(logits, batch_labels, reduction="mean")
            weighted_loss = F.binary_cross_entropy_with_logits(logits, batch_labels, pos_weight=pos_weight)
            loss = objective_bce_loss(
                logits,
                batch_labels,
                batch_importance,
                pos_weight,
                keep_frac,
                args.loss_type,
                args.importance_weight_max,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += unweighted_loss.item()
            train_weighted_loss += weighted_loss.item()
            train_objective_loss += loss.item()
            steps += 1

        valid_metrics = evaluate(
            model,
            valid_loader,
            device,
            args.kind,
            keep_frac,
            pos_weight=pos_weight,
            loss_type=args.loss_type,
            importance_weight_max=args.importance_weight_max,
        )
        metrics = {
            "epoch": epoch + 1,
            "train_loss": train_loss / max(1, steps),
            "train_weighted_loss": train_weighted_loss / max(1, steps),
            "train_objective_loss": train_objective_loss / max(1, steps),
            "val_loss": valid_metrics["loss"],
            "val_weighted_loss": valid_metrics["weighted_loss"],
            "val_objective_loss": valid_metrics["objective_loss"],
            "recall_at_k": valid_metrics["recall_at_k"],
            "precision_at_k": valid_metrics["precision_at_k"],
            "predictor_coverage": valid_metrics["predictor_coverage"],
            "oracle_coverage": valid_metrics["oracle_coverage"],
            "coverage_recall": valid_metrics["coverage_recall"],
        }
        metrics["loss"] = metrics["val_loss"]
        history.append(metrics)
        metric_value = float(metrics[args.selection_metric])
        if selection_is_better(args.selection_metric, metric_value, best_metric):
            best_metric = metric_value
            best_metrics = dict(metrics)
            best_state = copy_state_dict_to_cpu(model)
        write_header = not epoch_log_csv.exists()
        with epoch_log_csv.open("a", newline="") as f:
            fieldnames = [
                "model",
                "kind",
                "layer",
                "feature_kind",
                "feature_layer",
                "rank",
                "keep_frac",
                "label_strategy",
                "loss_type",
                "importance_weight_max",
                "epoch",
                "train_loss",
                "train_weighted_loss",
                "train_objective_loss",
                "val_loss",
                "val_weighted_loss",
                "val_objective_loss",
                "recall_at_k",
                "precision_at_k",
                "oracle_coverage",
                "predictor_coverage",
                "coverage_recall",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            row = {
                "model": args.model,
                "kind": args.kind,
                "layer": args.layer,
                "feature_kind": feature_kind,
                "feature_layer": feature_layer,
                "rank": args.rank,
                "keep_frac": keep_frac,
                "label_strategy": label_tag,
                "loss_type": args.loss_type,
                "importance_weight_max": args.importance_weight_max,
                **metrics,
            }
            writer.writerow(
                {fieldname: row[fieldname] for fieldname in fieldnames}
            )
        with epoch_log_jsonl.open("a") as f:
            f.write(
                json.dumps(
                    {
                        "model": args.model,
                        "kind": args.kind,
                        "layer": args.layer,
                        "feature_kind": feature_kind,
                        "feature_layer": feature_layer,
                        "rank": args.rank,
                        "keep_frac": keep_frac,
                        "label_strategy": label_tag,
                        "loss_type": args.loss_type,
                        "importance_weight_max": args.importance_weight_max,
                        "selection_metric": args.selection_metric,
                        "split_unit": args.split_unit,
                        **metrics,
                    }
                )
                + "\n"
            )
        print(json.dumps(metrics, sort_keys=True))

    checkpoint_path = output_root / f"layer_{args.layer}.pt"
    best_checkpoint_path = output_root / f"layer_{args.layer}_best.pt"
    last_checkpoint_path = output_root / f"layer_{args.layer}_last.pt"
    last_state = copy_state_dict_to_cpu(model)
    checkpoint = {
        "state_dict": best_state or model.state_dict(),
        "kind": args.kind,
        "model": args.model,
        "layer": args.layer,
        "feature_kind": feature_kind,
        "feature_layer": feature_layer,
        "target_kind": args.kind,
        "target_layer": args.layer,
        "rank": args.rank,
        "input_dim": input_dim,
        "output_dim": output_dim,
        "keep_frac": keep_frac,
        "label_strategy": label_tag,
        "loss_type": args.loss_type,
        "importance_weight_max": args.importance_weight_max,
        "metadata": metadata,
        "history": history,
        "split_unit": args.split_unit,
        "split_group_size": split_group_size,
        "train_num_tokens": len(train_idx),
        "valid_num_tokens": len(valid_idx),
        "selection_metric": args.selection_metric,
        "best_metric_value": best_metric,
        "best_metrics": best_metrics,
        "best_recall_at_k": best_metrics["recall_at_k"] if best_metrics else None,
        "epoch_log_csv": str(epoch_log_csv),
        "epoch_log_jsonl": str(epoch_log_jsonl),
    }
    torch.save(checkpoint, checkpoint_path)
    torch.save(checkpoint, best_checkpoint_path)
    last_checkpoint = {
        **checkpoint,
        "state_dict": last_state,
        "last_metrics": history[-1] if history else None,
    }
    torch.save(last_checkpoint, last_checkpoint_path)

    metrics_path = output_root / "metrics.csv"
    fieldnames = [
        "model",
        "kind",
        "layer",
        "feature_kind",
        "feature_layer",
        "rank",
        "keep_frac",
        "label_strategy",
        "loss_type",
        "importance_weight_max",
        "split_unit",
        "selection_metric",
        "best_metric_value",
        "best_recall_at_k",
        "checkpoint",
        "best_checkpoint",
        "last_checkpoint",
    ]
    write_header = prepare_csv_for_append(metrics_path, fieldnames)
    with metrics_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "model": args.model,
                "kind": args.kind,
                "layer": args.layer,
                "feature_kind": feature_kind,
                "feature_layer": feature_layer,
                "rank": args.rank,
                "keep_frac": keep_frac,
                "label_strategy": label_tag,
                "loss_type": args.loss_type,
                "importance_weight_max": args.importance_weight_max,
                "split_unit": args.split_unit,
                "selection_metric": args.selection_metric,
                "best_metric_value": best_metric,
                "best_recall_at_k": best_metrics["recall_at_k"] if best_metrics else None,
                "checkpoint": str(checkpoint_path),
                "best_checkpoint": str(best_checkpoint_path),
                "last_checkpoint": str(last_checkpoint_path),
            }
        )

    print(f"Wrote checkpoint to {checkpoint_path}")
    print(f"Wrote best checkpoint to {best_checkpoint_path}")
    print(f"Wrote last checkpoint to {last_checkpoint_path}")


if __name__ == "__main__":
    main()
