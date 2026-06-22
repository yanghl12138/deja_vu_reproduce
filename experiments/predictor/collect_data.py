from __future__ import annotations

import argparse
import importlib.util
import json
import sys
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
from experiments.common import modeling as common_modeling  # noqa: E402
from experiments.common.adapters import get_model_adapter  # noqa: E402
from experiments.common.targets import AttentionQueryHeadTarget  # noqa: E402
from models.opt.modeling_opt import OPTForCausalLM  # noqa: E402


def _load_local_hooks_module():
    spec = importlib.util.spec_from_file_location("predictor_local_hooks", PREDICTOR_DIR / "hooks.py")
    if spec is None or spec.loader is None:
        raise ImportError("Could not load experiments/predictor/hooks.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_hooks = _load_local_hooks_module()
PredictorDataCollector = _hooks.PredictorDataCollector
mlp_target_dim = _hooks.mlp_target_dim
model_num_layers = _hooks.model_num_layers
num_attention_heads = _hooks.num_attention_heads


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect DejaVu predictor training data from dense decoder-only LM passes.")
    parser.add_argument("--model", default="opt-125m")
    parser.add_argument("--model-root", default="~/models")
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
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--collect-kinds", nargs="+", choices=["mlp", "attn"], default=["mlp", "attn"])
    parser.add_argument(
        "--flush-every",
        type=int,
        default=0,
        help="Write collected tensors to per-layer shards every N batches. 0 keeps all tensors in memory.",
    )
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


def safe_name(value: str) -> str:
    return value.replace("/", "_").replace("\\", "_")


def torch_dtype(name: str, device: torch.device) -> torch.dtype:
    if device.type == "cpu":
        return torch.float32
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def _cat_or_empty(chunks: list[torch.Tensor], width: int) -> torch.Tensor:
    if chunks:
        return torch.cat(chunks, dim=0).contiguous()
    return torch.empty((0, width), dtype=torch.float16)


def _write_shards(
    output_dir: Path,
    collector: PredictorDataCollector,
    config,
    num_layers: int,
    collect_kinds: list[str],
    shard_idx: int,
) -> dict[str, int]:
    token_counts = {"mlp": 0, "attn": 0}
    mlp_dim = mlp_target_dim(config)
    attn_heads = num_attention_heads(config)
    for layer_idx in range(num_layers):
        layer_path = output_dir / f"layer_{layer_idx}"
        shard_path = layer_path / "shards"
        shard_path.mkdir(parents=True, exist_ok=True)

        if "mlp" in collect_kinds and collector.mlp_features[layer_idx]:
            features = _cat_or_empty(collector.mlp_features[layer_idx], config.hidden_size)
            importance = _cat_or_empty(collector.mlp_importance[layer_idx], mlp_dim)
            torch.save(features, shard_path / f"mlp_features_{shard_idx:05d}.pt")
            torch.save(importance, shard_path / f"mlp_importance_{shard_idx:05d}.pt")
            token_counts["mlp"] += int(features.shape[0])
            collector.mlp_features[layer_idx].clear()
            collector.mlp_importance[layer_idx].clear()

        if "attn" in collect_kinds and collector.attn_features[layer_idx]:
            features = _cat_or_empty(collector.attn_features[layer_idx], config.hidden_size)
            importance = _cat_or_empty(collector.attn_importance[layer_idx], attn_heads)
            torch.save(features, shard_path / f"attn_features_{shard_idx:05d}.pt")
            torch.save(importance, shard_path / f"attn_importance_{shard_idx:05d}.pt")
            token_counts["attn"] += int(features.shape[0])
            collector.attn_features[layer_idx].clear()
            collector.attn_importance[layer_idx].clear()

    return token_counts


def load_causal_lm(model_path: Path, dtype: torch.dtype):
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if getattr(config, "model_type", None) == "opt":
        model = OPTForCausalLM.from_pretrained(model_path, local_files_only=True, torch_dtype=dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=dtype)
    return model, config


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    dtype = common_modeling.torch_dtype(args.dtype, device)
    model_root = common_modeling.expand_path(args.model_root)
    model_path = common_modeling.resolve_model_path(model_root, args.model)
    result_model_name = common_modeling.output_model_name(args.model, model_path)
    output_dir = common_modeling.expand_path(
        args.output_dir
        or f"outputs/predictor_data/{result_model_name}/{common_modeling.safe_name(args.dataset)}_{common_modeling.safe_name(args.split)}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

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
    mlp_dim = mlp_target_dim(model.config)
    attn_heads = num_attention_heads(model.config)

    with torch.no_grad(), PredictorDataCollector(
        model,
        collect_mlp="mlp" in args.collect_kinds,
        collect_attn="attn" in args.collect_kinds,
    ) as collector:
        shard_idx = 0
        shard_token_counts = {"mlp": 0, "attn": 0}
        for batch_idx, (input_ids,) in enumerate(tqdm(dataloader, desc="collect"), start=1):
            input_ids = input_ids.to(device)
            _ = model(input_ids=input_ids, use_cache=False)
            if args.flush_every > 0 and batch_idx % args.flush_every == 0:
                counts = _write_shards(output_dir, collector, model.config, num_layers, args.collect_kinds, shard_idx)
                shard_token_counts["mlp"] += counts["mlp"]
                shard_token_counts["attn"] += counts["attn"]
                shard_idx += 1
        if args.flush_every > 0:
            counts = _write_shards(output_dir, collector, model.config, num_layers, args.collect_kinds, shard_idx)
            shard_token_counts["mlp"] += counts["mlp"]
            shard_token_counts["attn"] += counts["attn"]

    metadata = {
        "model": args.model,
        "model_name": result_model_name,
        "model_path": str(model_path),
        "model_type": getattr(config, "model_type", None),
        "adapter_name": adapter.adapter_name,
        "dataset": args.dataset,
        "split": args.split,
        "seq_len": args.seq_len,
        "num_sequences": args.num_sequences,
        "batch_size": args.batch_size,
        "dtype": str(dtype).replace("torch.", ""),
        "do_layer_norm_before": bool(getattr(model.config, "do_layer_norm_before", False)),
        "hidden_size": int(model.config.hidden_size),
        "ffn_dim": mlp_dim,
        "intermediate_size": mlp_dim,
        "mlp_target_dim": mlp_dim,
        "num_attention_heads": attn_heads,
        "num_key_value_heads": adapter.num_key_value_heads(),
        "num_key_value_groups": adapter.num_key_value_groups(),
        "num_hidden_layers": num_layers,
        "attn_granularity": AttentionQueryHeadTarget.granularity,
    }

    for layer_idx in range(num_layers):
        layer_path = output_dir / f"layer_{layer_idx}"
        layer_path.mkdir(parents=True, exist_ok=True)
        layer_meta = {**metadata, "layer": layer_idx}

        if "mlp" in args.collect_kinds:
            layer_meta["mlp_feature_source"] = collector.feature_sources.get(("mlp", layer_idx))
            layer_meta["mlp_importance_source"] = collector.importance_sources.get(("mlp", layer_idx))
            if args.flush_every > 0:
                layer_meta["mlp_num_tokens"] = int(shard_token_counts["mlp"] // num_layers)
                layer_meta["mlp_sharded"] = True
            else:
                mlp_features = _cat_or_empty(collector.mlp_features[layer_idx], model.config.hidden_size)
                mlp_importance = _cat_or_empty(collector.mlp_importance[layer_idx], mlp_dim)
                torch.save(mlp_features, layer_path / "mlp_features.pt")
                torch.save(mlp_importance, layer_path / "mlp_importance.pt")
                layer_meta["mlp_num_tokens"] = int(mlp_features.shape[0])

        if "attn" in args.collect_kinds:
            layer_meta["attn_feature_source"] = collector.feature_sources.get(("attn", layer_idx))
            layer_meta["attn_importance_source"] = collector.importance_sources.get(("attn", layer_idx))
            if args.flush_every > 0:
                layer_meta["attn_num_tokens"] = int(shard_token_counts["attn"] // num_layers)
                layer_meta["attn_sharded"] = True
            else:
                attn_features = _cat_or_empty(collector.attn_features[layer_idx], model.config.hidden_size)
                attn_importance = _cat_or_empty(collector.attn_importance[layer_idx], attn_heads)
                torch.save(attn_features, layer_path / "attn_features.pt")
                torch.save(attn_importance, layer_path / "attn_importance.pt")
                layer_meta["attn_num_tokens"] = int(attn_features.shape[0])

        (layer_path / "metadata.json").write_text(json.dumps(layer_meta, indent=2, sort_keys=True) + "\n")

    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(f"Wrote predictor data to {output_dir}")


if __name__ == "__main__":
    main()
