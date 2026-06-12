from __future__ import annotations

import argparse
import importlib.util
import json
import sys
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
from models.opt.modeling_opt import OPTForCausalLM  # noqa: E402


def _load_local_hooks_module():
    spec = importlib.util.spec_from_file_location("predictor_local_hooks", PREDICTOR_DIR / "hooks.py")
    if spec is None or spec.loader is None:
        raise ImportError("Could not load experiments/predictor/hooks.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


PredictorDataCollector = _load_local_hooks_module().PredictorDataCollector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect DejaVu predictor training data from dense OPT forward passes.")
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
    return parser.parse_args()


def expand_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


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


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    dtype = torch_dtype(args.dtype, device)
    model_path = expand_path(args.model_root) / args.model
    output_dir = expand_path(
        args.output_dir or f"outputs/predictor_data/{args.model}/{safe_name(args.dataset)}_{safe_name(args.split)}"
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

    model = OPTForCausalLM.from_pretrained(model_path, local_files_only=True, torch_dtype=dtype)
    model.to(device)
    model.eval()

    with torch.no_grad(), PredictorDataCollector(
        model,
        collect_mlp="mlp" in args.collect_kinds,
        collect_attn="attn" in args.collect_kinds,
    ) as collector:
        for (input_ids,) in tqdm(dataloader, desc="collect"):
            input_ids = input_ids.to(device)
            _ = model(input_ids=input_ids, use_cache=False)

    metadata = {
        "model": args.model,
        "dataset": args.dataset,
        "split": args.split,
        "seq_len": args.seq_len,
        "num_sequences": args.num_sequences,
        "batch_size": args.batch_size,
        "dtype": str(dtype).replace("torch.", ""),
        "do_layer_norm_before": bool(model.config.do_layer_norm_before),
        "hidden_size": int(model.config.hidden_size),
        "ffn_dim": int(model.config.ffn_dim),
        "num_attention_heads": int(model.config.num_attention_heads),
        "num_hidden_layers": int(model.config.num_hidden_layers),
    }

    for layer_idx in range(model.config.num_hidden_layers):
        layer_path = output_dir / f"layer_{layer_idx}"
        layer_path.mkdir(parents=True, exist_ok=True)
        layer_meta = {**metadata, "layer": layer_idx}

        if "mlp" in args.collect_kinds:
            mlp_features = _cat_or_empty(collector.mlp_features[layer_idx], model.config.hidden_size)
            mlp_importance = _cat_or_empty(collector.mlp_importance[layer_idx], model.config.ffn_dim)
            torch.save(mlp_features, layer_path / "mlp_features.pt")
            torch.save(mlp_importance, layer_path / "mlp_importance.pt")
            layer_meta["mlp_num_tokens"] = int(mlp_features.shape[0])

        if "attn" in args.collect_kinds:
            attn_features = _cat_or_empty(collector.attn_features[layer_idx], model.config.hidden_size)
            attn_importance = _cat_or_empty(collector.attn_importance[layer_idx], model.config.num_attention_heads)
            torch.save(attn_features, layer_path / "attn_features.pt")
            torch.save(attn_importance, layer_path / "attn_importance.pt")
            layer_meta["attn_num_tokens"] = int(attn_features.shape[0])

        (layer_path / "metadata.json").write_text(json.dumps(layer_meta, indent=2, sort_keys=True) + "\n")

    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(f"Wrote predictor data to {output_dir}")


if __name__ == "__main__":
    main()
