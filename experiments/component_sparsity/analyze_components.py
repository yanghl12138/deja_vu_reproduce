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
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPONENT_DIR = Path(__file__).resolve().parent
CONTEXT_DIR = REPO_ROOT / "experiments" / "contextual_sparsity"
for path in (REPO_ROOT, CONTEXT_DIR, COMPONENT_DIR):
    path_str = str(path)
    if path_str in sys.path:
        sys.path.remove(path_str)
    sys.path.insert(0, path_str)

from models.opt.modeling_opt import OPTForCausalLM  # noqa: E402

from data import build_token_blocks, make_dataloader  # noqa: E402
from metrics import ComponentAccumulator, aggregate_rows  # noqa: E402


DEFAULT_MLP_KEEP_FRACS = [0.01, 0.025, 0.05, 0.10]
DEFAULT_ATTN_KEEP_FRACS = [0.25, 0.50]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure native MLP neuron and attention head concentration in OPT.")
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
    parser.add_argument("--mlp-keep-fracs", nargs="+", type=float, default=DEFAULT_MLP_KEEP_FRACS)
    parser.add_argument("--attn-keep-fracs", nargs="+", type=float, default=DEFAULT_ATTN_KEEP_FRACS)
    parser.add_argument("--near-zero-eps", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    parser.add_argument("--output-dir", default="outputs/component_sparsity")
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


class ComponentSparsityCollector:
    def __init__(
        self,
        model: nn.Module,
        mode: str,
        mlp_keep_fracs: list[float],
        attn_keep_fracs: list[float],
        near_zero_eps: float,
    ):
        self.model = model
        self.mode = mode
        self.mlp_keep_fracs = mlp_keep_fracs
        self.attn_keep_fracs = attn_keep_fracs
        self.near_zero_eps = near_zero_eps
        self.handles: list[torch.utils.hooks.RemovableHandle] = []
        self.accumulators: dict[tuple[str, int], ComponentAccumulator] = {}

    def __enter__(self):
        layers = self.model.model.decoder.layers
        for layer_idx, layer in enumerate(layers):
            if self.mode in {"mlp", "both"}:
                self.accumulators[("mlp", layer_idx)] = ComponentAccumulator(
                    kind="mlp",
                    layer=layer_idx,
                    keep_fracs=self.mlp_keep_fracs,
                    near_zero_eps=self.near_zero_eps,
                )
                self.handles.append(layer.fc1.register_forward_hook(self._make_mlp_hook(layer_idx, layer)))

            if self.mode in {"attn", "both"}:
                self.accumulators[("attn", layer_idx)] = ComponentAccumulator(
                    kind="attn",
                    layer=layer_idx,
                    keep_fracs=self.attn_keep_fracs,
                    near_zero_eps=self.near_zero_eps,
                )
                self.handles.append(layer.self_attn.out_proj.register_forward_pre_hook(self._make_attn_hook(layer_idx, layer)))
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False

    def _make_mlp_hook(self, layer_idx: int, layer: nn.Module):
        accumulator = self.accumulators[("mlp", layer_idx)]

        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            with torch.no_grad():
                activated = layer.activation_fn(output.float())
                importance = activated.abs().reshape(-1, activated.shape[-1])
                accumulator.update(importance)
            return output

        return hook

    def _make_attn_hook(self, layer_idx: int, layer: nn.Module):
        accumulator = self.accumulators[("attn", layer_idx)]
        num_heads = int(layer.self_attn.num_heads)
        head_dim = int(layer.self_attn.head_dim)

        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            if hidden.shape[-1] != num_heads * head_dim:
                raise RuntimeError(
                    f"Layer {layer_idx} attention output dim {hidden.shape[-1]} "
                    f"does not match num_heads*head_dim={num_heads * head_dim}."
                )
            bsz, seq_len, _ = hidden.shape
            with torch.no_grad():
                heads = hidden.view(bsz, seq_len, num_heads, head_dim)
                importance = heads.float().norm(dim=-1).reshape(-1, num_heads)
                accumulator.update(importance)
            return None

        return hook

    def rows(self, model: str, dataset: str, split: str) -> list[dict]:
        rows = []
        for _, accumulator in sorted(self.accumulators.items(), key=lambda item: (item[0][0], item[0][1])):
            rows.extend(accumulator.rows(model=model, dataset=dataset, split=split))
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
        mode=args.mode,
        mlp_keep_fracs=args.mlp_keep_fracs,
        attn_keep_fracs=args.attn_keep_fracs,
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
    dtype = torch_dtype(args.dtype, device)
    model_root = expand_path(args.model_root)
    output_root = expand_path(args.output_dir)

    for model_name in args.models:
        model_path = model_root / model_name
        if not model_path.exists():
            raise FileNotFoundError(f"Model path does not exist: {model_path}")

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
        model_output_dir = output_root / model_name

        try:
            model = OPTForCausalLM.from_pretrained(model_path, local_files_only=True, torch_dtype=dtype)
            model.to(device)
            model.eval()

            layer_rows = analyze_model(
                model=model,
                dataloader=dataloader,
                device=device,
                args=args,
                model_name=model_name,
            )
            results = aggregate_rows(layer_rows)
            summary = {
                "args": vars(args),
                "model": model_name,
                "model_path": str(model_path),
                "device": str(device),
                "effective_dtype": str(dtype).replace("torch.", ""),
                "num_layers": len(model.model.decoder.layers),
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
