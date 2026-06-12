from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
CONTEXT_DIR = REPO_ROOT / "experiments" / "contextual_sparsity"
if str(CONTEXT_DIR) not in sys.path:
    sys.path.insert(0, str(CONTEXT_DIR))
PREDICTOR_DIR = Path(__file__).resolve().parent

from data import build_token_blocks, make_dataloader  # noqa: E402
from metrics import MetricTotals  # noqa: E402
from models.opt.modeling_opt import OPTForCausalLM  # noqa: E402


def _load_local_models_module():
    spec = importlib.util.spec_from_file_location("predictor_local_models", PREDICTOR_DIR / "models.py")
    if spec is None or spec.loader is None:
        raise ImportError("Could not load experiments/predictor/models.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


load_predictor_checkpoint = _load_local_models_module().load_predictor_checkpoint


def _load_local_hooks_module():
    spec = importlib.util.spec_from_file_location("predictor_local_hooks", PREDICTOR_DIR / "hooks.py")
    if spec is None or spec.loader is None:
        raise ImportError("Could not load experiments/predictor/hooks.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_hooks = _load_local_hooks_module()
MaskStats = _hooks.MaskStats
OracleAndPredictorMaskRecorder = _hooks.OracleAndPredictorMaskRecorder
PredictorMaskApplier = _hooks.PredictorMaskApplier
StaticMaskApplier = _hooks.StaticMaskApplier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DejaVu predictors against oracle sparse masks.")
    parser.add_argument("--model", default="opt-125m")
    parser.add_argument("--model-root", default="~/models")
    parser.add_argument("--predictor-dir", default="outputs/predictors/opt-125m")
    parser.add_argument("--dataset", choices=["wikitext", "c4"], default="wikitext")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--wikitext-root", default="~/datasets/wikitext")
    parser.add_argument("--wikitext-variant", default="wikitext-103-raw-v1")
    parser.add_argument("--c4-root", default="~/datasets/c4")
    parser.add_argument("--c4-shards", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--num-sequences", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    parser.add_argument("--mlp-keep-frac", type=float, default=0.10)
    parser.add_argument("--attn-keep-frac", type=float, default=0.50)
    parser.add_argument("--kinds", nargs="+", choices=["mlp", "attn"], default=["mlp", "attn"])
    parser.add_argument("--allow-missing-layers", action="store_true")
    parser.add_argument("--output-dir", default="outputs/predictor_eval/opt-125m")
    return parser.parse_args()


def expand_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def torch_dtype(name: str, device: torch.device) -> torch.dtype:
    if device.type == "cpu":
        return torch.float32
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def load_predictors(
    predictor_dir: Path,
    kinds: list[str],
    num_layers: int,
    device: torch.device,
    allow_missing: bool,
) -> tuple[dict[tuple[str, int], torch.nn.Module], list[dict]]:
    predictors = {}
    missing = []
    for kind in kinds:
        for layer in range(num_layers):
            path = predictor_dir / kind / f"layer_{layer}.pt"
            if not path.exists():
                missing.append({"kind": kind, "layer": layer, "path": str(path)})
                continue
            predictor, _ = load_predictor_checkpoint(path, map_location=device)
            predictor.to(device)
            predictor.eval()
            predictors[(kind, layer)] = predictor

    if missing and not allow_missing:
        preview = ", ".join(f"{m['kind']}:{m['layer']}" for m in missing[:8])
        raise FileNotFoundError(
            f"Missing {len(missing)} predictor checkpoints ({preview}). "
            "Pass --allow-missing-layers for partial smoke evaluation."
        )
    if not predictors:
        raise RuntimeError("No predictor checkpoints were loaded.")
    return predictors, missing


def merge_stats(target: dict[tuple[str, int], MaskStats], source: dict[tuple[str, int], MaskStats]) -> None:
    for key, stat in source.items():
        target[key].selected += stat.selected
        target[key].oracle += stat.oracle
        target[key].predicted += stat.predicted
        target[key].total_units += stat.total_units
        target[key].selected_importance += stat.selected_importance
        target[key].oracle_importance += stat.oracle_importance
        target[key].predicted_importance += stat.predicted_importance
        target[key].total_importance += stat.total_importance


def prefixed(prefix: str, metrics: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


@torch.no_grad()
def evaluate(model, dataloader, predictors, args, device: torch.device):
    oracle_totals = MetricTotals()
    predictor_totals = MetricTotals()
    all_stats: dict[tuple[str, int], MaskStats] = defaultdict(MaskStats)

    for (input_ids,) in tqdm(dataloader, desc="eval"):
        input_ids = input_ids.to(device)
        with OracleAndPredictorMaskRecorder(
            model,
            predictors=predictors,
            mlp_keep_frac=args.mlp_keep_frac,
            attn_keep_frac=args.attn_keep_frac,
        ) as recorder:
            dense_logits = model(input_ids=input_ids, use_cache=False).logits.detach().cpu()

        with StaticMaskApplier(model, recorder.oracle_masks):
            oracle_logits = model(input_ids=input_ids, use_cache=False).logits.detach().cpu()

        with PredictorMaskApplier(
            model,
            predictors=predictors,
            mlp_keep_frac=args.mlp_keep_frac,
            attn_keep_frac=args.attn_keep_frac,
        ):
            predictor_logits = model(input_ids=input_ids, use_cache=False).logits.detach().cpu()

        cpu_ids = input_ids.cpu()
        oracle_totals.add(dense_logits, oracle_logits, cpu_ids)
        predictor_totals.add(dense_logits, predictor_logits, cpu_ids)
        merge_stats(all_stats, recorder.stats)

    oracle_metrics = oracle_totals.as_dict()
    predictor_metrics = predictor_totals.as_dict()
    layer_rows = []
    for (kind, layer), stat in sorted(all_stats.items(), key=lambda item: (item[0][0], item[0][1])):
        row = {"kind": kind, "layer": layer, **stat.as_dict()}
        row["random_recall_baseline"] = args.mlp_keep_frac if kind == "mlp" else args.attn_keep_frac
        layer_rows.append(row)

    return oracle_metrics, predictor_metrics, layer_rows


def write_outputs(output_dir: Path, summary: dict, layer_rows: list[dict], result_row: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    with (output_dir / "layer_metrics.jsonl").open("w") as f:
        for row in layer_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    with (output_dir / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result_row.keys()))
        writer.writeheader()
        writer.writerow(result_row)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    dtype = torch_dtype(args.dtype, device)
    model_path = expand_path(args.model_root) / args.model
    predictor_dir = expand_path(args.predictor_dir)
    output_dir = expand_path(args.output_dir)

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    blocks = build_token_blocks(
        tokenizer=tokenizer,
        dataset_name=args.dataset,
        split=args.split,
        seq_len=args.seq_len,
        num_sequences=args.num_sequences,
        wikitext_root=args.wikitext_root,
        c4_root=args.c4_root,
        wikitext_variant=args.wikitext_variant,
        c4_shards=args.c4_shards,
    )
    dataloader = make_dataloader(blocks, args.batch_size)

    model = OPTForCausalLM.from_pretrained(model_path, local_files_only=True, torch_dtype=dtype)
    model.to(device)
    model.eval()
    predictors, missing = load_predictors(
        predictor_dir=predictor_dir,
        kinds=args.kinds,
        num_layers=int(model.config.num_hidden_layers),
        device=device,
        allow_missing=args.allow_missing_layers,
    )

    oracle_metrics, predictor_metrics, layer_rows = evaluate(model, dataloader, predictors, args, device)
    result_row = {
        "model": args.model,
        "dataset": args.dataset,
        "split": args.split,
        "seq_len": args.seq_len,
        "num_sequences": args.num_sequences,
        "batch_size": args.batch_size,
        "mlp_keep_frac": args.mlp_keep_frac,
        "attn_keep_frac": args.attn_keep_frac,
        "num_predictors": len(predictors),
        **prefixed("oracle", oracle_metrics),
        **prefixed("predictor", predictor_metrics),
    }
    summary = {
        "args": vars(args),
        "effective_dtype": str(dtype).replace("torch.", ""),
        "device": str(device),
        "missing_layers": missing,
        "result": result_row,
        "layer_metric_means": {
            key: sum(row[key] for row in layer_rows) / len(layer_rows)
            for key in [
                "recall_at_k",
                "precision_at_k",
                "oracle_coverage",
                "predictor_coverage",
                "coverage_recall",
            ]
        }
        if layer_rows
        else {},
    }
    write_outputs(output_dir, summary, layer_rows, result_row)
    print(json.dumps(result_row, indent=2, sort_keys=True))
    print(f"Wrote predictor eval to {output_dir}")


if __name__ == "__main__":
    main()
