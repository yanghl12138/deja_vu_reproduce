from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CONTEXT_DIR = REPO_ROOT / "experiments" / "contextual_sparsity"
PREDICTOR_DIR = REPO_ROOT / "experiments" / "predictor"
if str(CONTEXT_DIR) not in sys.path:
    sys.path.insert(0, str(CONTEXT_DIR))
if str(PREDICTOR_DIR) not in sys.path:
    sys.path.append(str(PREDICTOR_DIR))

from data import build_token_blocks, make_dataloader  # noqa: E402
from experiments.common import modeling as common_modeling  # noqa: E402
from experiments.common.adapters import get_model_adapter  # noqa: E402
from experiments.common.targets import AttentionQueryHeadTarget  # noqa: E402
from hooks import OracleMaskApplier, OracleMaskRecorder, layer_stats_as_rows, merge_layer_stats  # noqa: E402
from models.opt.modeling_opt import OPTForCausalLM  # noqa: E402


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_predictor_models = _load_module("decode_predictor_models", PREDICTOR_DIR / "models.py")
_predictor_hooks = _load_module("decode_predictor_hooks", PREDICTOR_DIR / "hooks.py")

load_predictor_checkpoint = _predictor_models.load_predictor_checkpoint
MaskStats = _predictor_hooks.MaskStats
OracleAndPredictorMaskRecorder = _predictor_hooks.OracleAndPredictorMaskRecorder
PredictorMaskApplier = _predictor_hooks.PredictorMaskApplier
StaticMaskApplier = _predictor_hooks.StaticMaskApplier


@dataclass
class DecodeMetricTotals:
    dense_loss_sum: float = 0.0
    sparse_loss_sum: float = 0.0
    kl_sum: float = 0.0
    mse_sum: float = 0.0
    top1_matches: float = 0.0
    topk_overlap_sum: float = 0.0
    token_count: float = 0.0

    @torch.no_grad()
    def add(
        self,
        dense_logits: torch.Tensor,
        sparse_logits: torch.Tensor,
        labels: torch.Tensor,
        topk: int = 5,
    ) -> None:
        dense = dense_logits.float()
        sparse = sparse_logits.float()
        labels = labels.reshape(-1)
        vocab = dense.shape[-1]
        if dense.shape != sparse.shape:
            raise RuntimeError(f"Mismatched logits: dense={tuple(dense.shape)} sparse={tuple(sparse.shape)}")
        if dense.shape[0] != labels.numel():
            raise RuntimeError(f"Mismatched labels: logits={tuple(dense.shape)} labels={tuple(labels.shape)}")

        self.dense_loss_sum += F.cross_entropy(dense, labels, reduction="sum").item()
        self.sparse_loss_sum += F.cross_entropy(sparse, labels, reduction="sum").item()

        dense_log_probs = F.log_softmax(dense, dim=-1)
        sparse_log_probs = F.log_softmax(sparse, dim=-1)
        self.kl_sum += F.kl_div(sparse_log_probs, dense_log_probs.exp(), reduction="sum").item()
        self.mse_sum += F.mse_loss(sparse, dense, reduction="sum").item() / vocab
        self.top1_matches += (sparse.argmax(dim=-1) == dense.argmax(dim=-1)).sum().item()

        k = max(1, min(topk, vocab))
        dense_topk = dense.topk(k, dim=-1).indices
        sparse_topk = sparse.topk(k, dim=-1).indices
        overlap = (dense_topk.unsqueeze(-1) == sparse_topk.unsqueeze(-2)).any(dim=-1).sum(dim=-1)
        self.topk_overlap_sum += (overlap.float() / float(k)).sum().item()
        self.token_count += float(labels.numel())

    def merge(self, other: "DecodeMetricTotals") -> None:
        self.dense_loss_sum += other.dense_loss_sum
        self.sparse_loss_sum += other.sparse_loss_sum
        self.kl_sum += other.kl_sum
        self.mse_sum += other.mse_sum
        self.top1_matches += other.top1_matches
        self.topk_overlap_sum += other.topk_overlap_sum
        self.token_count += other.token_count

    def as_dict(self) -> dict[str, float]:
        if self.token_count == 0:
            raise RuntimeError("No decode tokens were evaluated.")
        dense_loss = self.dense_loss_sum / self.token_count
        sparse_loss = self.sparse_loss_sum / self.token_count
        return {
            "dense_loss": dense_loss,
            "sparse_loss": sparse_loss,
            "loss_delta": sparse_loss - dense_loss,
            "dense_ppl": _safe_exp(dense_loss),
            "sparse_ppl": _safe_exp(sparse_loss),
            "ppl_ratio": _safe_exp(sparse_loss - dense_loss),
            "kl_dense_to_sparse": self.kl_sum / self.token_count,
            "logit_mse": self.mse_sum / self.token_count,
            "top1_agreement": self.top1_matches / self.token_count,
            "topk_overlap": self.topk_overlap_sum / self.token_count,
            "num_tokens": self.token_count,
        }


def _safe_exp(value: float) -> float:
    if value > 80:
        return float("inf")
    return math.exp(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate oracle and predictor sparsity during KV-cache decode.")
    parser.add_argument("--model", default="opt-125m")
    parser.add_argument("--model-root", default="~/models")
    parser.add_argument("--predictor-dir", default=None)
    parser.add_argument("--eval-predictor", action="store_true")
    parser.add_argument("--dataset", choices=["wikitext", "c4"], default="wikitext")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--wikitext-root", default="~/datasets/wikitext")
    parser.add_argument("--wikitext-variant", default="wikitext-103-raw-v1")
    parser.add_argument("--c4-root", default="~/datasets/c4")
    parser.add_argument("--c4-shards", type=int, default=1)
    parser.add_argument("--prompt-len", type=int, default=256)
    parser.add_argument("--decode-len", type=int, default=64)
    parser.add_argument("--num-sequences", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    parser.add_argument("--mlp-keep-frac", type=float, default=0.20)
    parser.add_argument("--attn-keep-frac", type=float, default=0.50)
    parser.add_argument("--kinds", nargs="+", choices=["mlp", "attn"], default=["mlp"])
    parser.add_argument("--layer-start", type=int, default=0)
    parser.add_argument("--layer-end", type=int, default=None, help="Exclusive target layer end.")
    parser.add_argument("--allow-missing-layers", action="store_true")
    parser.add_argument("--topk-overlap-k", type=int, default=5)
    parser.add_argument("--output-dir", default="outputs/decode_sparsity/opt-125m")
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


def mode_from_kinds(kinds: list[str]) -> str:
    unique = set(kinds)
    if unique == {"mlp"}:
        return "mlp"
    if unique == {"attn"}:
        return "attn"
    if unique == {"mlp", "attn"}:
        return "both"
    raise ValueError(f"Unsupported kinds: {kinds}")


def clone_cache(cache):
    if cache is None:
        return None
    cloned = DynamicCache(config=getattr(cache, "config", None))
    for layer_idx, layer in enumerate(cache.layers):
        if not getattr(layer, "is_initialized", False):
            continue
        cloned.update(layer.keys.clone(), layer.values.clone(), layer_idx)
    return cloned


def load_predictors(
    predictor_dir: Path,
    kinds: list[str],
    layer_start: int,
    layer_end: int,
    device: torch.device,
    allow_missing: bool,
) -> tuple[dict[tuple[str, int], nn.Module], dict[tuple[str, int], tuple[str, int]], list[dict]]:
    predictors: dict[tuple[str, int], nn.Module] = {}
    feature_sources: dict[tuple[str, int], tuple[str, int]] = {}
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


def merge_mask_stats(target: dict[tuple[str, int], MaskStats], source: dict[tuple[str, int], MaskStats]) -> None:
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
def full_forward_decode_logits(model, input_ids: torch.Tensor, prompt_len: int, decode_len: int) -> torch.Tensor:
    outputs = model(input_ids=input_ids, use_cache=False)
    start = prompt_len - 1
    end = start + decode_len
    return outputs.logits[:, start:end, :].detach().cpu()


@torch.no_grad()
def build_past_before_first_decode_token(model, input_ids: torch.Tensor, prompt_len: int):
    if prompt_len < 1:
        raise ValueError("--prompt-len must be at least 1.")
    if prompt_len == 1:
        return None, input_ids[:, :1]
    prefix = input_ids[:, : prompt_len - 1]
    outputs = model(input_ids=prefix, use_cache=True)
    return outputs.past_key_values, input_ids[:, prompt_len - 1 : prompt_len]


@torch.no_grad()
def evaluate_oracle_decode(model, dataloader, args, device: torch.device, layer_end: int):
    mode = mode_from_kinds(args.kinds)
    oracle_totals = DecodeMetricTotals()
    cache_check_totals = DecodeMetricTotals()
    step_oracle_totals: dict[int, DecodeMetricTotals] = defaultdict(DecodeMetricTotals)
    step_cache_check_totals: dict[int, DecodeMetricTotals] = defaultdict(DecodeMetricTotals)
    all_layer_stats = {}

    for (input_ids,) in tqdm(dataloader, desc="decode-oracle"):
        input_ids = input_ids.to(device)
        full_logits = full_forward_decode_logits(model, input_ids, args.prompt_len, args.decode_len)
        past, current_input = build_past_before_first_decode_token(model, input_ids, args.prompt_len)

        for step in range(args.decode_len):
            labels = input_ids[:, args.prompt_len + step].detach().cpu()
            with OracleMaskRecorder(
                model,
                mode=mode,
                mlp_keep_frac=args.mlp_keep_frac,
                attn_keep_frac=args.attn_keep_frac,
            ) as recorder:
                dense_outputs = model(
                    input_ids=current_input,
                    past_key_values=clone_cache(past),
                    use_cache=True,
                )
            dense_logits = dense_outputs.logits[:, -1, :].detach().cpu()

            with OracleMaskApplier(model, mode=mode, masks=recorder.masks):
                oracle_outputs = model(
                    input_ids=current_input,
                    past_key_values=clone_cache(past),
                    use_cache=True,
                )
            oracle_logits = oracle_outputs.logits[:, -1, :].detach().cpu()

            oracle_totals.add(dense_logits, oracle_logits, labels, topk=args.topk_overlap_k)
            cache_check_totals.add(full_logits[:, step, :], dense_logits, labels, topk=args.topk_overlap_k)
            step_oracle_totals[step].add(dense_logits, oracle_logits, labels, topk=args.topk_overlap_k)
            step_cache_check_totals[step].add(full_logits[:, step, :], dense_logits, labels, topk=args.topk_overlap_k)
            merge_layer_stats(all_layer_stats, recorder.stats)

            dense_next = model(input_ids=current_input, past_key_values=past, use_cache=True)
            past = dense_next.past_key_values
            if step + 1 < args.decode_len:
                current_input = input_ids[:, args.prompt_len + step : args.prompt_len + step + 1]

    layer_rows = layer_stats_as_rows(
        all_layer_stats,
        model_name=args.model,
        run_id="decode_oracle",
        loss_delta=oracle_totals.as_dict()["loss_delta"],
    )
    for row in layer_rows:
        row["phase"] = "oracle"
    step_rows = []
    for step in range(args.decode_len):
        row = {"step": step}
        row.update(prefixed("oracle", step_oracle_totals[step].as_dict()))
        row.update(prefixed("cache_check", step_cache_check_totals[step].as_dict()))
        step_rows.append(row)
    return oracle_totals.as_dict(), cache_check_totals.as_dict(), layer_rows, step_rows


@torch.no_grad()
def evaluate_predictor_decode(model, dataloader, predictors, feature_sources, args, device: torch.device):
    oracle_totals = DecodeMetricTotals()
    predictor_totals = DecodeMetricTotals()
    cache_check_totals = DecodeMetricTotals()
    step_oracle_totals: dict[int, DecodeMetricTotals] = defaultdict(DecodeMetricTotals)
    step_predictor_totals: dict[int, DecodeMetricTotals] = defaultdict(DecodeMetricTotals)
    step_cache_check_totals: dict[int, DecodeMetricTotals] = defaultdict(DecodeMetricTotals)
    all_stats: dict[tuple[str, int], MaskStats] = defaultdict(MaskStats)

    for (input_ids,) in tqdm(dataloader, desc="decode-predictor"):
        input_ids = input_ids.to(device)
        full_logits = full_forward_decode_logits(model, input_ids, args.prompt_len, args.decode_len)
        past, current_input = build_past_before_first_decode_token(model, input_ids, args.prompt_len)

        for step in range(args.decode_len):
            labels = input_ids[:, args.prompt_len + step].detach().cpu()
            with OracleAndPredictorMaskRecorder(
                model,
                predictors=predictors,
                mlp_keep_frac=args.mlp_keep_frac,
                attn_keep_frac=args.attn_keep_frac,
                feature_sources=feature_sources,
            ) as recorder:
                dense_outputs = model(
                    input_ids=current_input,
                    past_key_values=clone_cache(past),
                    use_cache=True,
                )
            dense_logits = dense_outputs.logits[:, -1, :].detach().cpu()

            with StaticMaskApplier(model, recorder.oracle_masks):
                oracle_outputs = model(
                    input_ids=current_input,
                    past_key_values=clone_cache(past),
                    use_cache=True,
                )
            oracle_logits = oracle_outputs.logits[:, -1, :].detach().cpu()

            with PredictorMaskApplier(
                model,
                predictors=predictors,
                mlp_keep_frac=args.mlp_keep_frac,
                attn_keep_frac=args.attn_keep_frac,
                feature_sources=feature_sources,
            ):
                predictor_outputs = model(
                    input_ids=current_input,
                    past_key_values=clone_cache(past),
                    use_cache=True,
                )
            predictor_logits = predictor_outputs.logits[:, -1, :].detach().cpu()

            oracle_totals.add(dense_logits, oracle_logits, labels, topk=args.topk_overlap_k)
            predictor_totals.add(dense_logits, predictor_logits, labels, topk=args.topk_overlap_k)
            cache_check_totals.add(full_logits[:, step, :], dense_logits, labels, topk=args.topk_overlap_k)
            step_oracle_totals[step].add(dense_logits, oracle_logits, labels, topk=args.topk_overlap_k)
            step_predictor_totals[step].add(dense_logits, predictor_logits, labels, topk=args.topk_overlap_k)
            step_cache_check_totals[step].add(full_logits[:, step, :], dense_logits, labels, topk=args.topk_overlap_k)
            merge_mask_stats(all_stats, recorder.stats)

            dense_next = model(input_ids=current_input, past_key_values=past, use_cache=True)
            past = dense_next.past_key_values
            if step + 1 < args.decode_len:
                current_input = input_ids[:, args.prompt_len + step : args.prompt_len + step + 1]

    layer_rows = []
    for (kind, layer), stat in sorted(all_stats.items(), key=lambda item: (item[0][0], item[0][1])):
        row = {"phase": "predictor", "kind": kind, "layer": layer, **stat.as_dict()}
        row["random_recall_baseline"] = args.mlp_keep_frac if kind == "mlp" else args.attn_keep_frac
        layer_rows.append(row)
    step_rows = []
    for step in range(args.decode_len):
        row = {"step": step}
        row.update(prefixed("oracle", step_oracle_totals[step].as_dict()))
        row.update(prefixed("predictor", step_predictor_totals[step].as_dict()))
        row.update(prefixed("cache_check", step_cache_check_totals[step].as_dict()))
        step_rows.append(row)
    return (
        oracle_totals.as_dict(),
        predictor_totals.as_dict(),
        cache_check_totals.as_dict(),
        layer_rows,
        step_rows,
    )


def mean_rows(rows: list[dict], keys: list[str]) -> dict[str, float]:
    out = {}
    for key in keys:
        values = [float(row[key]) for row in rows if key in row]
        if values:
            out[key] = sum(values) / len(values)
    return out


def write_outputs(output_dir: Path, summary: dict, result_row: dict, layer_rows: list[dict], step_rows: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    with (output_dir / "layer_metrics.jsonl").open("w") as f:
        for row in layer_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    with (output_dir / "step_metrics.jsonl").open("w") as f:
        for row in step_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    with (output_dir / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result_row.keys()))
        writer.writeheader()
        writer.writerow(result_row)


def main() -> None:
    args = parse_args()
    if args.prompt_len < 1:
        raise ValueError("--prompt-len must be at least 1.")
    if args.decode_len < 1:
        raise ValueError("--decode-len must be at least 1.")
    if args.eval_predictor and not args.predictor_dir:
        raise ValueError("--predictor-dir is required when --eval-predictor is set.")

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    dtype = common_modeling.torch_dtype(args.dtype, device)
    model_root = common_modeling.expand_path(args.model_root)
    model_path = common_modeling.resolve_model_path(model_root, args.model)
    result_model_name = common_modeling.output_model_name(args.model, model_path)
    output_dir = common_modeling.expand_path(args.output_dir)
    seq_len = args.prompt_len + args.decode_len

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    blocks = build_token_blocks(
        tokenizer=tokenizer,
        dataset_name=args.dataset,
        split=args.split,
        seq_len=seq_len,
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

    num_layers = adapter.num_layers()
    layer_end = num_layers if args.layer_end is None else args.layer_end
    if args.layer_start < 0 or layer_end > num_layers or args.layer_start >= layer_end:
        raise ValueError(f"Invalid layer range [{args.layer_start}, {layer_end}) for {num_layers} layers")
    if not args.eval_predictor and (args.layer_start != 0 or layer_end != num_layers):
        raise ValueError("Oracle-only decode currently evaluates all layers; omit --layer-start/--layer-end.")

    missing = []
    feature_sources = {}
    predictors = {}
    if args.eval_predictor:
        predictors, feature_sources, missing = load_predictors(
            predictor_dir=expand_path(args.predictor_dir),
            kinds=args.kinds,
            layer_start=args.layer_start,
            layer_end=layer_end,
            device=device,
            allow_missing=args.allow_missing_layers,
        )
        oracle_metrics, predictor_metrics, cache_check_metrics, layer_rows, step_rows = evaluate_predictor_decode(
            model=model,
            dataloader=dataloader,
            predictors=predictors,
            feature_sources=feature_sources,
            args=args,
            device=device,
        )
        result_row = {
            "model": result_model_name,
            "model_type": getattr(config, "model_type", None),
            "adapter_name": adapter.adapter_name,
            "dataset": args.dataset,
            "split": args.split,
            "prompt_len": args.prompt_len,
            "decode_len": args.decode_len,
            "num_sequences": args.num_sequences,
            "batch_size": args.batch_size,
            "kinds": "+".join(args.kinds),
            "layer_start": args.layer_start,
            "layer_end": layer_end,
            "mlp_keep_frac": args.mlp_keep_frac,
            "attn_keep_frac": args.attn_keep_frac,
            "num_predictors": len(predictors),
            "num_attention_heads": adapter.num_attention_heads(),
            "num_key_value_heads": adapter.num_key_value_heads(),
            "num_key_value_groups": adapter.num_key_value_groups(),
            "attn_granularity": AttentionQueryHeadTarget.granularity,
            "cache_policy": "dense_cache_current_token",
            **prefixed("oracle", oracle_metrics),
            **prefixed("predictor", predictor_metrics),
            **prefixed("cache_check", cache_check_metrics),
        }
    else:
        oracle_metrics, cache_check_metrics, layer_rows, step_rows = evaluate_oracle_decode(
            model=model,
            dataloader=dataloader,
            args=args,
            device=device,
            layer_end=layer_end,
        )
        result_row = {
            "model": result_model_name,
            "model_type": getattr(config, "model_type", None),
            "adapter_name": adapter.adapter_name,
            "dataset": args.dataset,
            "split": args.split,
            "prompt_len": args.prompt_len,
            "decode_len": args.decode_len,
            "num_sequences": args.num_sequences,
            "batch_size": args.batch_size,
            "kinds": "+".join(args.kinds),
            "layer_start": args.layer_start,
            "layer_end": layer_end,
            "mlp_keep_frac": args.mlp_keep_frac,
            "attn_keep_frac": args.attn_keep_frac,
            "num_predictors": 0,
            "num_attention_heads": adapter.num_attention_heads(),
            "num_key_value_heads": adapter.num_key_value_heads(),
            "num_key_value_groups": adapter.num_key_value_groups(),
            "attn_granularity": AttentionQueryHeadTarget.granularity,
            "cache_policy": "dense_cache_current_token",
            **prefixed("oracle", oracle_metrics),
            **prefixed("cache_check", cache_check_metrics),
        }

    summary = {
        "args": vars(args),
        "model_path": str(model_path),
        "model_name": result_model_name,
        "model_type": getattr(config, "model_type", None),
        "adapter_name": adapter.adapter_name,
        "cache_policy": "dense_cache_current_token",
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
        "oracle_layer_means": mean_rows(layer_rows, ["coverage", "retained_fraction"]),
        "predictor_layer_means": mean_rows(
            layer_rows,
            ["recall_at_k", "precision_at_k", "oracle_coverage", "predictor_coverage", "coverage_recall"],
        ),
    }
    write_outputs(output_dir, summary, result_row, layer_rows, step_rows)
    print(json.dumps(result_row, indent=2, sort_keys=True))
    print(f"Wrote decode sparsity eval to {output_dir}")


if __name__ == "__main__":
    main()
