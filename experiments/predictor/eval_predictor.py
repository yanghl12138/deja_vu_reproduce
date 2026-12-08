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
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
CONTEXT_DIR = REPO_ROOT / "experiments" / "contextual_sparsity"
if str(CONTEXT_DIR) not in sys.path:
    sys.path.insert(0, str(CONTEXT_DIR))
PREDICTOR_DIR = Path(__file__).resolve().parent

from data import build_token_blocks, make_dataloader  # noqa: E402
from metrics import MetricTotals  # noqa: E402
from experiments.common import modeling as common_modeling  # noqa: E402
from experiments.common.adapters import get_model_adapter  # noqa: E402
from experiments.common.targets import AttentionQueryHeadTarget  # noqa: E402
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
model_num_layers = _hooks.model_num_layers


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
    parser.add_argument("--layer-start", type=int, default=0, help="First target layer to load/evaluate.")
    parser.add_argument("--layer-end", type=int, default=None, help="Exclusive target layer end. Defaults to num_hidden_layers.")
    parser.add_argument("--allow-missing-layers", action="store_true")
    parser.add_argument("--output-dir", default="outputs/predictor_eval/opt-125m")
    parser.add_argument("--protocol-id", choices=["opt-predictor-factorial-v1"], default=None)
    parser.add_argument("--token-blocks", help="v1 frozen eval pool directory")
    parser.add_argument("--config-json", help="v1 immutable config JSON (one configs.jsonl row)")
    parser.add_argument("--checkpoint-kind", choices=["best", "last"], default="best")
    return parser.parse_args()


def expand_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def resolve_model_path(model_root: Path, model_name: str) -> Path:
    candidate = Path(model_name).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (model_root / model_name).resolve()


def output_model_name(model_name: str, model_path: Path) -> str:
    candidate = Path(model_name).expanduser()
    if candidate.is_absolute() or "/" in model_name:
        return model_path.name
    return model_name


def torch_dtype(name: str, device: torch.device) -> torch.dtype:
    if device.type == "cpu":
        return torch.float32
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def load_causal_lm(model_path: Path, dtype: torch.dtype):
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if getattr(config, "model_type", None) == "opt":
        model = OPTForCausalLM.from_pretrained(model_path, local_files_only=True, torch_dtype=dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=dtype)
    return model, config


def load_predictors(
    predictor_dir: Path,
    kinds: list[str],
    num_layers: int,
    layer_start: int,
    layer_end: int,
    device: torch.device,
    allow_missing: bool,
) -> tuple[dict[tuple[str, int], torch.nn.Module], dict[tuple[str, int], tuple[str, int]], list[dict]]:
    predictors = {}
    feature_sources = {}
    missing = []
    for kind in kinds:
        for layer in range(layer_start, layer_end):
            path = predictor_dir / kind / f"layer_{layer}.pt"
            if not path.exists():
                missing.append({"kind": kind, "layer": layer, "path": str(path)})
                continue
            predictor, checkpoint = load_predictor_checkpoint(path, map_location=device)
            predictor.to(device)
            predictor.eval()
            predictors[(kind, layer)] = predictor
            feature_sources[(kind, layer)] = (
                checkpoint.get("feature_kind", kind),
                int(checkpoint.get("feature_layer", layer)),
            )

    if missing and not allow_missing:
        preview = ", ".join(f"{m['kind']}:{m['layer']}" for m in missing[:8])
        raise FileNotFoundError(
            f"Missing {len(missing)} predictor checkpoints ({preview}). "
            "Pass --allow-missing-layers for partial smoke evaluation."
        )
    if not predictors:
        raise RuntimeError("No predictor checkpoints were loaded.")
    return predictors, feature_sources, missing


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
def evaluate(model, dataloader, predictors, feature_sources, args, device: torch.device):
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
            feature_sources=feature_sources,
        ) as recorder:
            dense_logits = model(input_ids=input_ids, use_cache=False).logits.detach().cpu()

        with StaticMaskApplier(model, recorder.oracle_masks):
            oracle_logits = model(input_ids=input_ids, use_cache=False).logits.detach().cpu()

        with PredictorMaskApplier(
            model,
            predictors=predictors,
            mlp_keep_frac=args.mlp_keep_frac,
            attn_keep_frac=args.attn_keep_frac,
            feature_sources=feature_sources,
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
    if args.protocol_id:
        from experiments.predictor.factorial import frozen_config, gpu_lock
        from experiments.predictor.factorial_core import model_fingerprint, read_json
        from experiments.predictor.factorial_lm import evaluate_config, load_opt
        if not args.token_blocks or not args.config_json or args.allow_missing_layers:
            raise ValueError("v1 requires --token-blocks/--config-json and forbids missing layers")
        config = frozen_config(read_json(args.config_json))
        model_path = resolve_model_path(expand_path(args.model_root), args.model)
        fp = model_fingerprint(model_path)
        with gpu_lock(args.output_dir, args.device):
            model = load_opt(model_path, args.model, args.device)
            result = evaluate_config(model, args.token_blocks, args.predictor_dir, args.output_dir,
                                     config, args.checkpoint_kind, fp)
        print(json.dumps(result, allow_nan=False))
        return
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    dtype = common_modeling.torch_dtype(args.dtype, device)
    model_root = common_modeling.expand_path(args.model_root)
    model_path = common_modeling.resolve_model_path(model_root, args.model)
    result_model_name = common_modeling.output_model_name(args.model, model_path)
    predictor_dir = common_modeling.expand_path(args.predictor_dir)
    output_dir = common_modeling.expand_path(args.output_dir)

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

    model, config = common_modeling.load_causal_lm(model_path, dtype)
    model.to(device)
    model.eval()
    adapter = get_model_adapter(model)
    num_layers = model_num_layers(model)
    layer_end = num_layers if args.layer_end is None else args.layer_end
    if args.layer_start < 0 or layer_end > num_layers or args.layer_start >= layer_end:
        raise ValueError(
            f"Invalid layer range [{args.layer_start}, {layer_end}) for "
            f"{num_layers} layers"
        )
    predictors, feature_sources, missing = load_predictors(
        predictor_dir=predictor_dir,
        kinds=args.kinds,
        num_layers=num_layers,
        layer_start=args.layer_start,
        layer_end=layer_end,
        device=device,
        allow_missing=args.allow_missing_layers,
    )

    oracle_metrics, predictor_metrics, layer_rows = evaluate(model, dataloader, predictors, feature_sources, args, device)
    result_row = {
        "model": result_model_name,
        "model_type": getattr(config, "model_type", None),
        "adapter_name": adapter.adapter_name,
        "dataset": args.dataset,
        "split": args.split,
        "seq_len": args.seq_len,
        "num_sequences": args.num_sequences,
        "batch_size": args.batch_size,
        "layer_start": args.layer_start,
        "layer_end": layer_end,
        "mlp_keep_frac": args.mlp_keep_frac,
        "attn_keep_frac": args.attn_keep_frac,
        "num_predictors": len(predictors),
        "num_attention_heads": adapter.num_attention_heads(),
        "num_key_value_heads": adapter.num_key_value_heads(),
        "num_key_value_groups": adapter.num_key_value_groups(),
        "attn_granularity": AttentionQueryHeadTarget.granularity,
        **prefixed("oracle", oracle_metrics),
        **prefixed("predictor", predictor_metrics),
    }
    summary = {
        "args": vars(args),
        "model_path": str(model_path),
        "model_name": result_model_name,
        "model_type": getattr(config, "model_type", None),
        "adapter_name": adapter.adapter_name,
        "effective_dtype": str(dtype).replace("torch.", ""),
        "device": str(device),
        "num_attention_heads": adapter.num_attention_heads(),
        "num_key_value_heads": adapter.num_key_value_heads(),
        "num_key_value_groups": adapter.num_key_value_groups(),
        "attn_granularity": AttentionQueryHeadTarget.granularity,
        "layer_start": args.layer_start,
        "layer_end": layer_end,
        "feature_sources": {f"{kind}:{layer}": f"{src_kind}:{src_layer}" for (kind, layer), (src_kind, src_layer) in feature_sources.items()},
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
