from __future__ import annotations

import argparse
import hashlib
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
    parser.add_argument("--protocol-id", choices=["opt-predictor-factorial-v1"], default=None)
    parser.add_argument("--token-blocks", help="v1 frozen pool directory containing pool.json and tokens.pt")
    parser.add_argument("--layer", type=int, default=None, help="Layer for v1 or optional preactivation collection")
    parser.add_argument(
        "--preactivation-reference-dir",
        help="Collect one OPT-125M signed fc1 sidecar, requiring exact alignment with this historical cache",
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


def _reference_tensor(layer_path: Path, name: str) -> torch.Tensor:
    path = layer_path / f"mlp_{name}.pt"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=True)
    shards = sorted((layer_path / "shards").glob(f"mlp_{name}_*.pt"))
    if not shards:
        raise FileNotFoundError(f"Missing historical mlp_{name} under {layer_path}")
    return torch.cat([torch.load(p, map_location="cpu", weights_only=True) for p in shards])


def _check_alignment(actual: torch.Tensor, reference: torch.Tensor, name: str) -> dict:
    if actual.shape != reference.shape:
        raise ValueError(f"{name} alignment shape mismatch: recollected={tuple(actual.shape)}, reference={tuple(reference.shape)}")
    if not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
        raise ValueError(f"{name} alignment contains non-finite values")
    # Match the historical collector's storage conversion, not its LM compute dtype.
    stored = actual.to(torch.float16)
    difference = (stored.float() - reference.float()).abs()
    max_diff = difference.max().item() if difference.numel() else 0.0
    mismatches = int((stored != reference).sum().item())
    if mismatches:
        raise ValueError(f"{name} alignment failed: mismatches={mismatches}, max_abs_diff={max_diff}")
    return {"exact": True, "max_abs_diff": max_diff, "mismatches": mismatches, "shape": list(actual.shape)}


def collect_preactivation_layer(model, dataloader, device, layer_idx: int, reference_dir: Path, output_dir: Path, metadata: dict) -> dict:
    """Collect only one layer; publish a sidecar only after exact reference alignment."""
    reference_dir, output_dir = reference_dir.resolve(), output_dir.resolve()
    if output_dir == reference_dir or output_dir.is_relative_to(reference_dir) or reference_dir.is_relative_to(output_dir):
        raise ValueError("Preactivation output and historical reference must be separate, non-nested directories")
    adapter = get_model_adapter(model)
    if adapter.model_type != "opt" or getattr(model.config, "activation_function", None) != "relu":
        raise ValueError("Preactivation collection supports only OPT ReLU MLP")
    layers = adapter.decoder_layers()
    if not 0 <= layer_idx < len(layers):
        raise ValueError(f"Invalid layer {layer_idx}; model has {len(layers)} layers")
    layer_path = output_dir / f"layer_{layer_idx}"
    if (layer_path / "mlp_preactivation.pt").exists() or (layer_path / "metadata.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing preactivation output under {layer_path}")
    reference_path = reference_dir / f"layer_{layer_idx}"
    reference_metadata = json.loads((reference_path / "metadata.json").read_text())
    for key in ("model", "layer", "seq_len", "num_sequences", "dtype", "dataset", "split", "batch_size"):
        expected = layer_idx if key == "layer" else metadata.get(key)
        if reference_metadata.get(key) != expected:
            raise ValueError(f"Reference metadata {key} mismatch: expected={expected!r}, reference={reference_metadata.get(key)!r}")
    layer = layers[layer_idx]
    features, importance, preactivation = [], [], []
    spec = adapter.feature_source(layer, "mlp")

    def feature_hook(module, inputs, output=None):
        hidden = inputs[0] if spec.hook_type == "pre" else output
        features.append(hidden.detach().reshape(-1, hidden.shape[-1]).cpu().to(torch.float16))

    def fc1_hook(module, inputs, output):
        raw = output.detach().reshape(-1, output.shape[-1]).float().cpu()
        if not torch.isfinite(raw).all():
            raise ValueError("Non-finite signed fc1 output")
        preactivation.append(raw)
        importance.append(layer.activation_fn(raw).abs().to(torch.float16))

    handles = [spec.module.register_forward_pre_hook(feature_hook) if spec.hook_type == "pre"
               else spec.module.register_forward_hook(feature_hook), layer.fc1.register_forward_hook(fc1_hook)]
    token_hash = hashlib.sha256()
    sequences = tokens = 0
    try:
        with torch.no_grad():
            for (input_ids,) in tqdm(dataloader, desc=f"preactivation layer {layer_idx}"):
                ids = input_ids.detach().cpu().to(torch.int64).contiguous()
                token_hash.update(ids.numpy().astype("<i8", copy=False).tobytes())
                sequences += ids.shape[0]
                tokens += ids.numel()
                model(input_ids=input_ids.to(device), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    if sequences != metadata["num_sequences"] or tokens != sequences * metadata["seq_len"]:
        raise ValueError(f"Token count mismatch: sequences={sequences}, tokens={tokens}")
    if not features or not preactivation or not importance:
        raise ValueError("Expected feature/fc1 hooks did not execute")
    alignment = {}
    for name, chunks in (("features", features), ("importance", importance)):
        alignment[name] = _check_alignment(torch.cat(chunks), _reference_tensor(reference_path, name), name)
        chunks.clear()
    raw = torch.cat(preactivation).contiguous()
    if raw.shape != (tokens, int(model.config.ffn_dim)):
        raise ValueError(f"Signed fc1 shape mismatch: {tuple(raw.shape)}")
    result = {
        **metadata, "layer": layer_idx, "model_type": "opt", "activation_function": "relu",
        "storage_dtype": "float32", "mlp_num_tokens": tokens, "reference_dir": str(reference_dir),
        "feature_source": spec.source, "preactivation_source": "signed_fc1_output",
        "token_ids_sha256": token_hash.hexdigest(), "token_hash_encoding": "row-major little-endian int64",
        "alignment": alignment,
    }
    layer_path.mkdir(parents=True, exist_ok=True)
    torch.save(raw, layer_path / "mlp_preactivation.pt")
    (layer_path / "metadata.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


PREACTIVATION_MODELS = {
    "opt-125m": (768, 3072, 12),
    "opt-350m": (1024, 4096, 24),
    "opt-1.3b": (2048, 8192, 24),
    "opt-6.7b": (4096, 16384, 32),
}


def _validate_preactivation_args(args, model_path: Path, device, dtype) -> None:
    if args.protocol_id or args.layer is None or not args.output_dir:
        raise ValueError("Preactivation mode requires --layer and explicit --output-dir, without --protocol-id")
    if (model_path.name not in PREACTIVATION_MODELS or args.dataset != "wikitext" or args.split != "train"
            or args.seq_len != 256 or args.num_sequences != 64 or args.batch_size != 1
            or args.collect_kinds != ["mlp"] or args.flush_every != 0
            or args.dtype != "bfloat16" or dtype != torch.bfloat16):
        raise ValueError("Preactivation mode requires opt-125m/opt-350m/opt-1.3b/opt-6.7b, wikitext train, seq-len=256, num-sequences=64, batch-size=1, collect-kinds=mlp, dtype=bfloat16 and flush-every=0")
    reference, output = expand_path(args.preactivation_reference_dir), expand_path(args.output_dir)
    if output == reference or output.is_relative_to(reference) or reference.is_relative_to(output):
        raise ValueError("Preactivation output and historical reference must be separate, non-nested directories")


def main() -> None:
    args = parse_args()
    if args.protocol_id and args.preactivation_reference_dir:
        raise ValueError("Preactivation mode cannot be combined with --protocol-id")
    if args.protocol_id:
        from experiments.predictor.factorial import gpu_lock
        from experiments.predictor.factorial_core import model_fingerprint
        from experiments.predictor.factorial_lm import collect_layer, load_opt
        if not args.token_blocks or args.layer is None or not args.output_dir:
            raise ValueError("v1 requires --token-blocks, --layer and explicit --output-dir")
        model_path = resolve_model_path(expand_path(args.model_root), args.model)
        fp = model_fingerprint(model_path)
        with gpu_lock(args.output_dir, args.device):
            model = load_opt(model_path, args.model, args.device)
            result = collect_layer(model, args.token_blocks, Path(args.output_dir) / f"layer_{args.layer}", args.layer, fp)
        print(json.dumps(result, allow_nan=False))
        return
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    dtype = common_modeling.torch_dtype(args.dtype, device)
    model_root = common_modeling.expand_path(args.model_root)
    model_path = common_modeling.resolve_model_path(model_root, args.model)
    result_model_name = common_modeling.output_model_name(args.model, model_path)
    output_dir = common_modeling.expand_path(
        args.output_dir
        or f"outputs/predictor_data/{result_model_name}/{common_modeling.safe_name(args.dataset)}_{common_modeling.safe_name(args.split)}"
    )
    if args.preactivation_reference_dir:
        _validate_preactivation_args(args, model_path, device, dtype)
    else:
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
    if args.preactivation_reference_dir:
        expected_dims = PREACTIVATION_MODELS[model_path.name]
        if (getattr(config, "hidden_size", None), getattr(config, "ffn_dim", None),
                getattr(config, "num_hidden_layers", None)) != expected_dims:
            raise ValueError(f"Preactivation mode requires {model_path.name} dimensions {expected_dims}")
        result = collect_preactivation_layer(
            model, dataloader, device, args.layer, expand_path(args.preactivation_reference_dir), output_dir,
            {"model": args.model, "model_path": str(model_path), "dataset": args.dataset,
             "split": args.split, "seq_len": args.seq_len, "num_sequences": args.num_sequences,
             "batch_size": args.batch_size, "dtype": str(dtype).replace("torch.", "")},
        )
        print(json.dumps(result, allow_nan=False))
        return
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
