from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
from pathlib import Path
from typing import Iterable

import torch
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.opt.modeling_opt import OPTForCausalLM  # noqa: E402

from experiments.common import modeling as common_modeling  # noqa: E402
from experiments.common.adapters import get_model_adapter  # noqa: E402
from experiments.common.targets import ATTENTION_GRANULARITIES  # noqa: E402
from data import build_token_blocks, make_dataloader  # noqa: E402
from hooks import OracleMaskApplier, OracleMaskRecorder, layer_stats_as_rows, merge_layer_stats  # noqa: E402
from metrics import MetricTotals  # noqa: E402


DEFAULT_MLP_KEEP_FRACS = [0.01, 0.025, 0.05, 0.10, 1.0]
DEFAULT_ATTN_KEEP_FRACS = [0.25, 0.50, 1.0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Oracle contextual sparsity experiment for local decoder-only checkpoints.")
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
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    parser.add_argument("--output-dir", default="outputs/contextual_sparsity")
    return parser.parse_args()


def torch_dtype(name: str, device: torch.device) -> torch.dtype:
    if device.type == "cpu":
        return torch.float32
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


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


def get_decoder_layers(model) -> torch.nn.ModuleList:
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


def load_causal_lm(model_path: Path, dtype: torch.dtype):
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if getattr(config, "model_type", None) == "opt":
        model = OPTForCausalLM.from_pretrained(model_path, local_files_only=True, torch_dtype=dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=dtype)
    return model, config


def sparsity_grid(mode: str, mlp_fracs: list[float], attn_fracs: list[float]) -> Iterable[tuple[float, float]]:
    if mode == "mlp":
        for mlp_frac in mlp_fracs:
            yield mlp_frac, 1.0
    elif mode == "attn":
        for attn_frac in attn_fracs:
            yield 1.0, attn_frac
    else:
        for mlp_frac in mlp_fracs:
            for attn_frac in attn_fracs:
                yield mlp_frac, attn_frac


@torch.no_grad()
def evaluate_sparse_config(
    model,
    dataloader,
    device: torch.device,
    mode: str,
    mlp_keep_frac: float,
    attn_keep_frac: float,
    model_name: str,
    run_id: str,
    attn_granularity: str,
):
    totals = MetricTotals()
    combined_stats = {}
    for (input_ids,) in tqdm(dataloader, desc="oracle", leave=False):
        input_ids = input_ids.to(device)
        with OracleMaskRecorder(
            model,
            mode=mode,
            mlp_keep_frac=mlp_keep_frac,
            attn_keep_frac=attn_keep_frac,
            attn_granularity=attn_granularity,
        ) as recorder:
            dense_logits = model(input_ids=input_ids, use_cache=False).logits.detach().cpu()

        with OracleMaskApplier(model, mode=mode, masks=recorder.masks, attn_granularity=attn_granularity):
            sparse_logits = model(input_ids=input_ids, use_cache=False).logits.detach().cpu()

        totals.add(dense_logits, sparse_logits, input_ids.cpu())
        merge_layer_stats(combined_stats, recorder.stats)

    metrics = totals.as_dict()
    layer_stats = layer_stats_as_rows(
        combined_stats,
        model_name=model_name,
        run_id=run_id,
        loss_delta=metrics["loss_delta"],
    )
    return metrics, layer_stats


def write_outputs(output_dir: Path, summary: dict, results: list[dict], layer_stats: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    if results:
        with (output_dir / "results.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

    with (output_dir / "layer_stats.jsonl").open("w") as f:
        for row in layer_stats:
            f.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    dtype = common_modeling.torch_dtype(args.dtype, device)
    model_root = common_modeling.expand_path(args.model_root)
    output_dir = common_modeling.expand_path(args.output_dir)

    results: list[dict] = []
    all_layer_stats: list[dict] = []
    summary = {
        "args": vars(args),
        "device": str(device),
        "effective_dtype": str(dtype).replace("torch.", ""),
        "results": results,
    }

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

        try:
            model, config = common_modeling.load_causal_lm(model_path, dtype)
            model.to(device)
            model.eval()
            adapter = get_model_adapter(model)

            for mlp_keep_frac, attn_keep_frac in sparsity_grid(args.mode, args.mlp_keep_fracs, args.attn_keep_fracs):
                run_id = (
                    f"{result_model_name}_{args.mode}_{args.attn_granularity}_"
                    f"mlp{mlp_keep_frac:g}_attn{attn_keep_frac:g}"
                )
                print(f"Running {run_id}")
                metrics, layer_stats = evaluate_sparse_config(
                    model=model,
                    dataloader=dataloader,
                    device=device,
                    mode=args.mode,
                    mlp_keep_frac=mlp_keep_frac,
                    attn_keep_frac=attn_keep_frac,
                    model_name=result_model_name,
                    run_id=run_id,
                    attn_granularity=args.attn_granularity,
                )
                row = {
                    "model": result_model_name,
                    "model_type": getattr(config, "model_type", None),
                    "dataset": args.dataset,
                    "split": args.split,
                    "mode": args.mode,
                    "adapter_name": adapter.adapter_name,
                    "num_layers": adapter.num_layers(),
                    "num_attention_heads": adapter.num_attention_heads(),
                    "num_key_value_heads": adapter.num_key_value_heads(),
                    "num_key_value_groups": adapter.num_key_value_groups(),
                    "attn_granularity": args.attn_granularity,
                    "seq_len": args.seq_len,
                    "num_sequences": args.num_sequences,
                    "batch_size": args.batch_size,
                    "mlp_keep_frac": mlp_keep_frac,
                    "attn_keep_frac": attn_keep_frac,
                    **metrics,
                }
                results.append(row)

                for stat in layer_stats:
                    stat["mlp_keep_frac"] = mlp_keep_frac
                    stat["attn_keep_frac"] = attn_keep_frac
                    stat["attn_granularity"] = args.attn_granularity
                all_layer_stats.extend(layer_stats)

                write_outputs(output_dir, summary, results, all_layer_stats)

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

    write_outputs(output_dir, summary, results, all_layer_stats)
    print(f"\nWrote results to {output_dir}")


if __name__ == "__main__":
    main()
