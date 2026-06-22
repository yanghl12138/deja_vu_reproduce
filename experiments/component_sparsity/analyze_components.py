from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPONENT_DIR = Path(__file__).resolve().parent
CONTEXT_DIR = REPO_ROOT / "experiments" / "contextual_sparsity"
for path in (REPO_ROOT, CONTEXT_DIR, COMPONENT_DIR):
    path_str = str(path)
    if path_str in sys.path:
        sys.path.remove(path_str)
    sys.path.insert(0, path_str)

from models.opt.modeling_opt import OPTForCausalLM  # noqa: E402

from experiments.common import modeling as common_modeling  # noqa: E402
from experiments.common.adapters import AttentionSpec, get_model_adapter  # noqa: E402
from experiments.common.hooks import HookHandleGroup  # noqa: E402
from experiments.common.targets import (  # noqa: E402
    ATTENTION_GRANULARITIES,
    AttentionGranularity,
    AttentionKVGroupTarget,
    AttentionQueryHeadTarget,
    MLPIntermediateTarget,
)
from data import build_token_blocks, make_dataloader  # noqa: E402
from metrics import ComponentAccumulator, aggregate_rows  # noqa: E402


DEFAULT_MLP_KEEP_FRACS = [0.01, 0.025, 0.05, 0.10]
DEFAULT_ATTN_KEEP_FRACS = [0.25, 0.50]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure native MLP neuron and attention head concentration in decoder-only LMs."
    )
    parser.add_argument("--models", nargs="+", default=["opt-125m", "opt-350m"])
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
    parser.add_argument("--mode", choices=["mlp", "attn", "both"], default="both")
    parser.add_argument("--attn-granularity", choices=ATTENTION_GRANULARITIES, default="query_head")
    parser.add_argument("--mlp-keep-fracs", nargs="+", type=float, default=DEFAULT_MLP_KEEP_FRACS)
    parser.add_argument("--attn-keep-fracs", nargs="+", type=float, default=DEFAULT_ATTN_KEEP_FRACS)
    parser.add_argument("--near-zero-eps", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    parser.add_argument("--output-dir", default="outputs/component_sparsity")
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


def get_decoder_layers(model: nn.Module):
    core = getattr(model, "model", None)
    if core is None:
        raise RuntimeError(f"Unsupported model structure: {type(model).__name__} has no .model module.")
    if hasattr(core, "decoder") and hasattr(core.decoder, "layers"):
        return core.decoder.layers
    if hasattr(core, "layers"):
        return core.layers
    raise RuntimeError(
        f"Unsupported model structure: {type(model).__name__}. "
        "Expected .model.decoder.layers or .model.layers."
    )


def find_mlp_down_projection(layer: nn.Module) -> tuple[nn.Module, str]:
    if hasattr(layer, "fc2"):
        return layer.fc2, "fc2_input"
    mlp = getattr(layer, "mlp", None)
    if mlp is not None and hasattr(mlp, "down_proj"):
        return mlp.down_proj, "down_proj_input"
    if hasattr(layer, "down_proj"):
        return layer.down_proj, "down_proj_input"
    raise RuntimeError(f"Unsupported MLP structure in layer {type(layer).__name__}.")


def find_attention_output_projection(layer: nn.Module) -> tuple[nn.Module, nn.Module, str]:
    attn = getattr(layer, "self_attn", None)
    if attn is None:
        raise RuntimeError(f"Unsupported attention structure in layer {type(layer).__name__}: no self_attn.")
    if hasattr(attn, "out_proj"):
        return attn.out_proj, attn, "out_proj_input"
    if hasattr(attn, "o_proj"):
        return attn.o_proj, attn, "o_proj_input"
    raise RuntimeError(f"Unsupported attention projection in layer {type(layer).__name__}.")


def attention_shape(attn: nn.Module, config) -> tuple[int, int]:
    num_heads = getattr(attn, "num_heads", None)
    if num_heads is None:
        num_heads = getattr(attn, "num_attention_heads", None)
    if num_heads is None:
        num_heads = getattr(config, "num_attention_heads", None)
    if num_heads is None:
        raise RuntimeError(f"Could not infer attention head count for {type(attn).__name__}.")

    head_dim = getattr(attn, "head_dim", None)
    if head_dim is None:
        hidden_size = getattr(attn, "hidden_size", None)
        if hidden_size is None:
            hidden_size = getattr(config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = getattr(config, "word_embed_proj_dim", None)
        if hidden_size is None:
            raise RuntimeError(f"Could not infer hidden size for {type(attn).__name__}.")
        head_dim = int(hidden_size) // int(num_heads)
    return int(num_heads), int(head_dim)


def load_causal_lm(model_path: Path, dtype: torch.dtype):
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if getattr(config, "model_type", None) == "opt":
        model = OPTForCausalLM.from_pretrained(model_path, local_files_only=True, torch_dtype=dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=dtype)
    return model, config


class ComponentSparsityCollector:
    def __init__(
        self,
        model: nn.Module,
        config,
        mode: str,
        mlp_keep_fracs: list[float],
        attn_keep_fracs: list[float],
        attn_granularity: AttentionGranularity,
        near_zero_eps: float,
    ):
        self.model = model
        self.config = config
        self.adapter = get_model_adapter(model)
        self.mode = mode
        self.mlp_keep_fracs = mlp_keep_fracs
        self.attn_keep_fracs = attn_keep_fracs
        self.attn_granularity = attn_granularity
        self.near_zero_eps = near_zero_eps
        self.handles = HookHandleGroup()
        self.accumulators: dict[tuple[str, int], ComponentAccumulator] = {}
        self.sources: dict[tuple[str, int], str] = {}

    def __enter__(self):
        layers = self.adapter.decoder_layers()
        for layer_idx, layer in enumerate(layers):
            if self.mode in {"mlp", "both"}:
                mlp_target = self.adapter.mlp_importance_target(layer)
                self.accumulators[("mlp", layer_idx)] = ComponentAccumulator(
                    kind="mlp",
                    layer=layer_idx,
                    keep_fracs=self.mlp_keep_fracs,
                    near_zero_eps=self.near_zero_eps,
                )
                self.sources[("mlp", layer_idx)] = mlp_target.source
                self.handles.append(mlp_target.module.register_forward_pre_hook(self._make_mlp_hook(layer_idx)))

            if self.mode in {"attn", "both"}:
                attn_spec = self.adapter.attention_output(layer)
                self.accumulators[("attn", layer_idx)] = ComponentAccumulator(
                    kind="attn",
                    layer=layer_idx,
                    keep_fracs=self.attn_keep_fracs,
                    near_zero_eps=self.near_zero_eps,
                )
                self.sources[("attn", layer_idx)] = attn_spec.source
                self.handles.append(
                    attn_spec.projection.register_forward_pre_hook(self._make_attn_hook(layer_idx, attn_spec))
                )
        return self

    def __exit__(self, exc_type, exc, tb):
        self.handles.remove_all()
        return False

    def _make_mlp_hook(self, layer_idx: int):
        accumulator = self.accumulators[("mlp", layer_idx)]

        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            with torch.no_grad():
                importance = MLPIntermediateTarget.down_projection_importance(hidden).reshape(-1, hidden.shape[-1])
                accumulator.update(importance)
            return None

        return hook

    def _make_attn_hook(self, layer_idx: int, attn_spec: AttentionSpec):
        accumulator = self.accumulators[("attn", layer_idx)]

        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            with torch.no_grad():
                if self.attn_granularity == "kv_group":
                    importance = AttentionKVGroupTarget.flat_importance(
                        hidden,
                        attn_spec.num_heads,
                        attn_spec.num_key_value_heads,
                        attn_spec.head_dim,
                        layer_idx,
                    )
                else:
                    importance = AttentionQueryHeadTarget.flat_importance(
                        hidden, attn_spec.num_heads, attn_spec.head_dim, layer_idx
                    )
                accumulator.update(importance)
            return None

        return hook

    def rows(self, model: str, dataset: str, split: str) -> list[dict]:
        rows = []
        for key, accumulator in sorted(self.accumulators.items(), key=lambda item: (item[0][0], item[0][1])):
            source = self.sources.get(key, "")
            for row in accumulator.rows(model=model, dataset=dataset, split=split):
                row["importance_source"] = source
                row["attn_granularity"] = self.attn_granularity
                rows.append(row)
        return rows


@torch.no_grad()
def analyze_model(
    model,
    dataloader,
    device: torch.device,
    args: argparse.Namespace,
    model_name: str,
) -> list[dict]:
    with ComponentSparsityCollector(
        model=model,
        config=model.config,
        mode=args.mode,
        mlp_keep_fracs=args.mlp_keep_fracs,
        attn_keep_fracs=args.attn_keep_fracs,
        attn_granularity=args.attn_granularity,
        near_zero_eps=args.near_zero_eps,
    ) as collector:
        for (input_ids,) in tqdm(dataloader, desc=f"{model_name} dense", leave=False):
            model(input_ids=input_ids.to(device), use_cache=False)
    return collector.rows(model=model_name, dataset=args.dataset, split=args.split)


def write_outputs(output_dir: Path, summary: dict, results: list[dict], layer_rows: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    if results:
        with (output_dir / "results.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

    with (output_dir / "layer_stats.jsonl").open("w") as f:
        for row in layer_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    dtype = common_modeling.torch_dtype(args.dtype, device)
    model_root = common_modeling.expand_path(args.model_root)
    output_root = common_modeling.expand_path(args.output_dir)

    for model_name in args.models:
        model_path = common_modeling.resolve_model_path(model_root, model_name)
        if not model_path.exists():
            raise FileNotFoundError(f"Model path does not exist: {model_path}")
        result_model_name = common_modeling.output_model_name(model_name, model_path)

        print(f"\n=== Loading {model_name} from {model_path} ===")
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
        model_output_dir = output_root / result_model_name

        try:
            model, config = common_modeling.load_causal_lm(model_path, dtype=dtype)
            model.to(device)
            model.eval()
            adapter = get_model_adapter(model)

            layer_rows = analyze_model(
                model=model,
                dataloader=dataloader,
                device=device,
                args=args,
                model_name=result_model_name,
            )
            results = aggregate_rows(layer_rows)
            summary = {
                "args": vars(args),
                "model": result_model_name,
                "model_path": str(model_path),
                "model_type": getattr(config, "model_type", None),
                "adapter_name": adapter.adapter_name,
                "device": str(device),
                "effective_dtype": str(dtype).replace("torch.", ""),
                "num_layers": adapter.num_layers(),
                "num_attention_heads": adapter.num_attention_heads(),
                "num_key_value_heads": adapter.num_key_value_heads(),
                "num_key_value_groups": adapter.num_key_value_groups(),
                "attn_granularity": args.attn_granularity,
                "num_layer_rows": len(layer_rows),
                "results": results,
            }
            write_outputs(model_output_dir, summary, results, layer_rows)
            print(f"Wrote results to {model_output_dir}")
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError(
                "CUDA OOM. Try smaller --seq-len, --num-sequences, --batch-size, "
                "a smaller --models list, or --device cpu."
            ) from exc
        finally:
            if "model" in locals():
                del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
