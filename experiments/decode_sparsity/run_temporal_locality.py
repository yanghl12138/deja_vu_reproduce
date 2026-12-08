from __future__ import annotations

import argparse
import csv
import json
import math
import hashlib
import platform
import time
import sys
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
from torch import nn
from tqdm import tqdm
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CONTEXT_DIR = REPO_ROOT / "experiments" / "contextual_sparsity"
if str(CONTEXT_DIR) not in sys.path:
    sys.path.insert(0, str(CONTEXT_DIR))

from data import build_token_blocks, make_dataloader  # noqa: E402
from experiments.common import modeling as common_modeling  # noqa: E402
from experiments.common.hooks import HookHandleGroup  # noqa: E402
from experiments.common.targets import AttentionQueryHeadTarget, topk_mask_with_keep  # noqa: E402
from experiments.decode_sparsity.run_decode_sparsity import (  # noqa: E402
    build_past_before_first_decode_token,
    clone_cache,
)


Kind = Literal["mlp", "attn"]
ScoreKey = tuple[Kind, int]
MetricKey = tuple[Kind, int, float]
LocalKey = tuple[Kind, int, float, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure OPT decode-time sparsity mask temporal locality.")
    parser.add_argument("--model", default="opt-125m")
    parser.add_argument("--model-root", default="~/models")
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
    parser.add_argument("--kinds", nargs="+", choices=["mlp", "attn"], default=["mlp"])
    parser.add_argument("--mlp-keep-fracs", nargs="+", type=float, default=[0.20])
    parser.add_argument("--attn-keep-fracs", nargs="+", type=float, default=[0.50])
    parser.add_argument("--lags", nargs="+", type=int, default=[1])
    parser.add_argument("--selection-modes", nargs="+", choices=["post_relu_topk", "positive_only", "pre_relu_topk"], default=["post_relu_topk"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle-repeats", type=int, default=20)
    parser.add_argument("--frequency-windows", nargs="+", type=int, default=None,
                        help="Run positive-only frequency collection for these sliding-window lengths; skip overlap/shuffling.")
    parser.add_argument("--output-dir", default="outputs/decode_temporal_locality/opt-125m")
    return parser.parse_args()


def validate_keep_fracs(values: list[float], name: str) -> list[float]:
    out = sorted(set(float(value) for value in values))
    for value in out:
        if value <= 0.0 or value > 1.0:
            raise ValueError(f"{name} values must be in (0, 1], got {value}.")
    return out


def validate_args(args: argparse.Namespace) -> None:
    if args.prompt_len < 1:
        raise ValueError("--prompt-len must be at least 1.")
    if args.decode_len < 1:
        raise ValueError("--decode-len must be at least 1.")
    if args.frequency_windows is not None:
        args.frequency_windows = sorted(set(args.frequency_windows))
        if any(w < 1 or w > args.decode_len for w in args.frequency_windows):
            raise ValueError("Frequency windows must be in [1, decode_len].")
        if args.kinds != ["mlp"] or args.selection_modes != ["positive_only"]:
            raise ValueError("Frequency collection requires --kinds mlp --selection-modes positive_only.")
    if not args.lags:
        raise ValueError("--lags must not be empty.")
    if args.shuffle_repeats < 1:
        raise ValueError("--shuffle-repeats must be positive.")
    if len(set(args.selection_modes)) != len(args.selection_modes):
        raise ValueError("--selection-modes must not contain duplicates.")
    if args.selection_modes != ["post_relu_topk"] and args.kinds != ["mlp"]:
        raise ValueError("Selection-rule comparison is MLP-only; use --kinds mlp.")
    args.mlp_keep_fracs = validate_keep_fracs(args.mlp_keep_fracs, "--mlp-keep-fracs")
    args.attn_keep_fracs = validate_keep_fracs(args.attn_keep_fracs, "--attn-keep-fracs")
    args.lags = sorted(set(int(lag) for lag in args.lags))
    for lag in args.lags:
        if lag < 1:
            raise ValueError(f"--lags values must be positive, got {lag}.")
        if lag >= args.decode_len and args.frequency_windows is None:
            raise ValueError(f"--lags values must be smaller than --decode-len={args.decode_len}, got {lag}.")


class OPTDecodeScoreRecorder:
    """Record current-token OPT MLP and attention importance scores during dense decode."""

    def __init__(self, model: nn.Module, kinds: list[Kind], record_pre_activation: bool = False):
        self.model = model
        self.kinds = set(kinds)
        self.record_pre_activation = record_pre_activation
        self.handles = HookHandleGroup()
        self.scores: dict[ScoreKey, torch.Tensor] = {}
        self.pre_activation: dict[ScoreKey, torch.Tensor] = {}

    def __enter__(self):
        layers = self.model.model.decoder.layers
        config = self.model.config
        for layer_idx, layer in enumerate(layers):
            if "mlp" in self.kinds:
                self.handles.append(layer.fc1.register_forward_hook(self._make_mlp_hook(layer_idx, layer)))
            if "attn" in self.kinds:
                attn = layer.self_attn
                self.handles.append(
                    attn.out_proj.register_forward_pre_hook(self._make_attn_hook(layer_idx, attn, config))
                )
        return self

    def __exit__(self, exc_type, exc, tb):
        self.handles.remove_all()
        return False

    def _make_mlp_hook(self, layer_idx: int, layer: nn.Module):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            with torch.no_grad():
                scores = layer.activation_fn(output.float()).abs().reshape(-1, output.shape[-1])
                self.scores[("mlp", layer_idx)] = scores.detach().cpu()
                if self.record_pre_activation:
                    self.pre_activation[("mlp", layer_idx)] = output.detach().float().reshape(-1, output.shape[-1]).cpu()
            return output

        return hook

    def _make_attn_hook(self, layer_idx: int, attn: nn.Module, config):
        num_heads = int(getattr(attn, "num_heads", getattr(config, "num_attention_heads")))
        head_dim = int(getattr(attn, "head_dim", config.hidden_size // num_heads))

        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            with torch.no_grad():
                scores = AttentionQueryHeadTarget.flat_importance(hidden, num_heads, head_dim, layer_idx)
                self.scores[("attn", layer_idx)] = scores.detach().cpu()
            return None

        return hook


@dataclass
class LocalOverlapAccumulator:
    kind: Kind
    layer: int
    keep_frac: float
    lag: int
    sample_count: int = 0
    overlap_recall_sum: float = 0.0
    jaccard_sum: float = 0.0
    mask_agreement_sum: float = 0.0

    def add(self, current: torch.Tensor, previous: torch.Tensor) -> None:
        if current.shape != previous.shape:
            raise RuntimeError(f"Mask shape mismatch: current={tuple(current.shape)} previous={tuple(previous.shape)}")
        current = current.bool()
        previous = previous.bool()
        intersection = (current & previous).sum(dim=-1).float()
        current_count = current.sum(dim=-1).float().clamp_min(1.0)
        union = (current | previous).sum(dim=-1).float().clamp_min(1.0)
        agreement = (current == previous).float().mean(dim=-1)
        tokens = int(current.shape[0])
        self.sample_count += tokens
        self.overlap_recall_sum += float((intersection / current_count).sum().item())
        self.jaccard_sum += float((intersection / union).sum().item())
        self.mask_agreement_sum += float(agreement.sum().item())

    def as_dict(self, model: str, dataset: str, split: str) -> dict:
        if self.sample_count == 0:
            raise RuntimeError(f"No local overlap samples for {self.kind} layer {self.layer} lag {self.lag}")
        overlap = self.overlap_recall_sum / self.sample_count
        return {
            "model": model,
            "dataset": dataset,
            "split": split,
            "kind": self.kind,
            "layer": self.layer,
            "keep_frac": self.keep_frac,
            "lag": self.lag,
            "num_samples": self.sample_count,
            "overlap_recall": overlap,
            "jaccard": self.jaccard_sum / self.sample_count,
            "mask_agreement": self.mask_agreement_sum / self.sample_count,
            "random_overlap_baseline": self.keep_frac,
            "overlap_lift": overlap / self.keep_frac if self.keep_frac > 0 else 0.0,
        }


@dataclass
class FrequencyAccumulator:
    kind: Kind
    layer: int
    keep_frac: float
    decode_len: int
    window_count: int = 0
    unit_count: int | None = None
    always_on_sum: float = 0.0
    mostly_on_sum: float = 0.0
    never_on_sum: float = 0.0
    rarely_on_sum: float = 0.0
    unique_selected_sum: float = 0.0
    mean_frequency_sum: float = 0.0
    entropy_sum: float = 0.0
    gini_sum: float = 0.0

    def add_counts(self, counts: torch.Tensor) -> None:
        if counts.ndim != 2:
            raise ValueError(f"counts must be [batch, units], got {tuple(counts.shape)}")
        freqs = counts.float() / float(self.decode_len)
        batch, units = freqs.shape
        if self.unit_count is None:
            self.unit_count = units
        elif self.unit_count != units:
            raise ValueError(f"Unit count changed from {self.unit_count} to {units}.")
        self.window_count += batch
        self.always_on_sum += float((freqs == 1.0).float().mean(dim=-1).sum().item())
        self.mostly_on_sum += float((freqs >= 0.8).float().mean(dim=-1).sum().item())
        self.never_on_sum += float((freqs == 0.0).float().mean(dim=-1).sum().item())
        self.rarely_on_sum += float((freqs <= 0.05).float().mean(dim=-1).sum().item())
        self.unique_selected_sum += float((freqs > 0.0).float().mean(dim=-1).sum().item())
        self.mean_frequency_sum += float(freqs.mean(dim=-1).sum().item())
        self.entropy_sum += float(normalized_entropy(freqs).sum().item())
        self.gini_sum += float(gini(freqs).sum().item())

    def as_dict(self, model: str, dataset: str, split: str) -> dict:
        if self.window_count == 0:
            raise RuntimeError(f"No frequency windows for {self.kind} layer {self.layer}")
        return {
            "model": model,
            "dataset": dataset,
            "split": split,
            "kind": self.kind,
            "layer": self.layer,
            "keep_frac": self.keep_frac,
            "decode_len": self.decode_len,
            "num_windows": self.window_count,
            "num_units": int(self.unit_count or 0),
            "always_on_rate": self.always_on_sum / self.window_count,
            "mostly_on_rate": self.mostly_on_sum / self.window_count,
            "never_on_rate": self.never_on_sum / self.window_count,
            "rarely_on_rate": self.rarely_on_sum / self.window_count,
            "unique_selected_fraction": self.unique_selected_sum / self.window_count,
            "mean_frequency": self.mean_frequency_sum / self.window_count,
            "frequency_entropy": self.entropy_sum / self.window_count,
            "frequency_gini": self.gini_sum / self.window_count,
            "random_never_on": (1.0 - self.keep_frac) ** self.decode_len,
            "random_always_on": self.keep_frac ** self.decode_len,
        }


def normalized_entropy(values: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    if values.shape[-1] <= 1:
        return torch.zeros(values.shape[0], dtype=values.dtype)
    totals = values.sum(dim=-1)
    probs = values / totals.clamp_min(eps).unsqueeze(-1)
    entropy = -(probs * probs.clamp_min(eps).log()).sum(dim=-1)
    norm = math.log(float(values.shape[-1]))
    return torch.where(totals > 0, entropy / norm, torch.zeros_like(entropy))


def gini(values: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    units = values.shape[-1]
    if units <= 1:
        return torch.zeros(values.shape[0], dtype=values.dtype)
    sorted_values = values.sort(dim=-1).values
    totals = sorted_values.sum(dim=-1)
    index = torch.arange(1, units + 1, dtype=values.dtype)
    numerator = ((2.0 * index - units - 1.0) * sorted_values).sum(dim=-1)
    out = numerator / (float(units) * totals.clamp_min(eps))
    return torch.where(totals > 0, out.clamp_min(0.0), torch.zeros_like(out))


@dataclass
class TemporalLocalityTracker:
    keep_fracs_by_kind: dict[Kind, list[float]]
    lags: list[int]
    decode_len: int
    histories: dict[MetricKey, deque[torch.Tensor]] = field(default_factory=dict)
    frequency_counts: dict[MetricKey, torch.Tensor] = field(default_factory=dict)
    local: dict[LocalKey, LocalOverlapAccumulator] = field(default_factory=dict)
    frequency: dict[MetricKey, FrequencyAccumulator] = field(default_factory=dict)

    def observe(self, scores_by_key: dict[ScoreKey, torch.Tensor]) -> None:
        for (kind, layer), scores in scores_by_key.items():
            if scores.ndim != 2:
                raise ValueError(f"scores must be [tokens, units], got {tuple(scores.shape)}")
            for keep_frac in self.keep_fracs_by_kind[kind]:
                mask, _ = topk_mask_with_keep(scores, keep_frac)
                metric_key = (kind, layer, keep_frac)
                self._observe_mask(metric_key, mask.cpu())

    def _observe_mask(self, metric_key: MetricKey, mask: torch.Tensor) -> None:
        kind, layer, keep_frac = metric_key
        if metric_key not in self.frequency_counts:
            self.frequency_counts[metric_key] = torch.zeros(mask.shape, dtype=torch.int32)
        self.frequency_counts[metric_key] += mask.to(dtype=torch.int32)

        history = self.histories.setdefault(metric_key, deque(maxlen=max(self.lags)))
        for lag in self.lags:
            if len(history) >= lag:
                local_key = (kind, layer, keep_frac, lag)
                if local_key not in self.local:
                    self.local[local_key] = LocalOverlapAccumulator(kind, layer, keep_frac, lag)
                self.local[local_key].add(mask, list(history)[-lag])
        history.append(mask.clone())

    def finish_window(self) -> None:
        for metric_key, counts in self.frequency_counts.items():
            kind, layer, keep_frac = metric_key
            if metric_key not in self.frequency:
                self.frequency[metric_key] = FrequencyAccumulator(kind, layer, keep_frac, self.decode_len)
            self.frequency[metric_key].add_counts(counts)
        self.histories.clear()
        self.frequency_counts.clear()


def keep_fracs_for_kind(args: argparse.Namespace) -> dict[Kind, list[float]]:
    out: dict[Kind, list[float]] = {}
    if "mlp" in args.kinds:
        out["mlp"] = args.mlp_keep_fracs
    if "attn" in args.kinds:
        out["attn"] = args.attn_keep_fracs
    return out


@torch.no_grad()
def run_temporal_locality(model, dataloader, args, device: torch.device) -> TemporalLocalityTracker:
    tracker = TemporalLocalityTracker(keep_fracs_for_kind(args), args.lags, args.decode_len)
    for (input_ids,) in tqdm(dataloader, desc="decode-temporal-locality"):
        input_ids = input_ids.to(device)
        past, current_input = build_past_before_first_decode_token(model, input_ids, args.prompt_len)
        for step in range(args.decode_len):
            with OPTDecodeScoreRecorder(model, args.kinds) as recorder:
                model(input_ids=current_input, past_key_values=clone_cache(past), use_cache=True)
            tracker.observe(recorder.scores)
            dense_next = model(input_ids=current_input, past_key_values=past, use_cache=True)
            past = dense_next.past_key_values
            if step + 1 < args.decode_len:
                current_input = input_ids[:, args.prompt_len + step : args.prompt_len + step + 1]
        tracker.finish_window()
    return tracker


def mean_by_key(rows: list[dict], key: str, group_key: str = "kind") -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if key in row:
            grouped[str(row[group_key])].append(float(row[key]))
    return {name: sum(values) / len(values) for name, values in grouped.items() if values}


def result_rows(local_rows: list[dict], frequency_rows: list[dict], args, model_name: str, model_type: str) -> list[dict]:
    groups: dict[tuple[str, float], dict[str, list[dict]]] = defaultdict(lambda: {"local": [], "frequency": []})
    for row in local_rows:
        groups[(str(row["kind"]), float(row["keep_frac"]))]["local"].append(row)
    for row in frequency_rows:
        groups[(str(row["kind"]), float(row["keep_frac"]))]["frequency"].append(row)

    rows = []
    for (kind, keep_frac), group in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1])):
        local = group["local"]
        freq = group["frequency"]
        row = {
            "model": model_name,
            "model_type": model_type,
            "dataset": args.dataset,
            "split": args.split,
            "prompt_len": args.prompt_len,
            "decode_len": args.decode_len,
            "num_sequences": args.num_sequences,
            "batch_size": args.batch_size,
            "kind": kind,
            "keep_frac": keep_frac,
            "lags": "+".join(str(lag) for lag in args.lags),
        }
        for field_name, rows_for_field in [
            ("overlap_recall", local),
            ("jaccard", local),
            ("mask_agreement", local),
            ("overlap_lift", local),
            ("always_on_rate", freq),
            ("mostly_on_rate", freq),
            ("never_on_rate", freq),
            ("rarely_on_rate", freq),
            ("unique_selected_fraction", freq),
            ("mean_frequency", freq),
            ("frequency_entropy", freq),
            ("frequency_gini", freq),
        ]:
            values = [float(item[field_name]) for item in rows_for_field if field_name in item]
            row[field_name] = sum(values) / len(values) if values else ""
        rows.append(row)
    return rows


def write_outputs(output_dir: Path, summary: dict, local_rows: list[dict], frequency_rows: list[dict], rows: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    with (output_dir / "local_overlap_metrics.jsonl").open("w") as f:
        for row in local_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    with (output_dir / "global_frequency_metrics.jsonl").open("w") as f:
        for row in frequency_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    fieldnames = list(rows[0].keys()) if rows else []
    with (output_dir / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def run_selection_comparison(model, dataloader, args, device: torch.device, output_dir: Path) -> dict:
    """Observe all selection rules on identical dense trajectories; never apply masks."""
    from experiments.decode_sparsity.temporal_metrics import analyze_window, selection_masks, summarize_windows

    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "sequence_local_metrics.jsonl").exists():
        raise FileExistsError(f"Refusing to overwrite comparison outputs: {output_dir}")
    local_rows, frequency_rows = [], []
    timings = dict(dense_seconds=0.0, selection_seconds=0.0, statistics_seconds=0.0, write_seconds=0.0)
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sequence_id = 0
    with (output_dir / "sequence_local_metrics.jsonl").open("w") as local_file, (output_dir / "sequence_frequency_metrics.jsonl").open("w") as frequency_file:
        for (input_ids,) in tqdm(dataloader, desc="selection-comparison"):
            tick = time.perf_counter()
            input_ids = input_ids.to(device)
            past, current_input = build_past_before_first_decode_token(model, input_ids, args.prompt_len)
            pre_by_layer = defaultdict(list)
            for step in range(args.decode_len):
                with OPTDecodeScoreRecorder(model, ["mlp"], record_pre_activation=True) as recorder:
                    model(input_ids=current_input, past_key_values=clone_cache(past), use_cache=True)
                for (_, layer), z in recorder.pre_activation.items():
                    pre_by_layer[layer].append(z)
                dense_next = model(input_ids=current_input, past_key_values=past, use_cache=True)
                past = dense_next.past_key_values
                if step + 1 < args.decode_len:
                    current_input = input_ids[:, args.prompt_len + step : args.prompt_len + step + 1]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings["dense_seconds"] += time.perf_counter() - tick
            batch_size = input_ids.shape[0]
            # One permutation bank per sequence, shared by all layers and rules.
            banks = []
            for batch_idx in range(batch_size):
                generator = torch.Generator().manual_seed(args.seed + sequence_id + batch_idx)
                banks.append(torch.stack([torch.randperm(args.decode_len, generator=generator) for _ in range(args.shuffle_repeats)]))
            for layer, steps in pre_by_layer.items():
                tick = time.perf_counter()
                pre = torch.stack(steps)  # [time, batch, intermediate], CPU, like legacy top-k.
                masks = selection_masks(pre, args.selection_modes, args.mlp_keep_fracs)
                positive = pre > 0
                timings["selection_seconds"] += time.perf_counter() - tick
                for batch_idx in range(batch_size):
                    for (mode, keep_frac), mask in masks.items():
                        tick = time.perf_counter()
                        local, frequency = analyze_window(mask[:, batch_idx].to(device), positive[:, batch_idx].to(device), args.lags, banks[batch_idx])
                        timings["statistics_seconds"] += time.perf_counter() - tick
                        metadata = dict(sequence_id=sequence_id + batch_idx, layer=layer, selection_mode=mode, keep_frac=keep_frac)
                        tick = time.perf_counter()
                        for row in local:
                            row.update(metadata)
                            local_rows.append(row)
                            local_file.write(json.dumps(row, allow_nan=False) + "\n")
                        frequency.update(metadata)
                        frequency_rows.append(frequency)
                        frequency_file.write(json.dumps(frequency, allow_nan=False) + "\n")
                        timings["write_seconds"] += time.perf_counter() - tick
            sequence_id += batch_size
            local_file.flush()
            frequency_file.flush()
            progress = dict(completed_sequences=sequence_id, planned_sequences=args.num_sequences, elapsed_seconds=time.perf_counter() - started, timings=timings)
            (output_dir / "progress.json").write_text(json.dumps(progress, indent=2) + "\n")
            print(json.dumps(progress), flush=True)
    aggregates = summarize_windows(local_rows, seed=args.seed)
    with (output_dir / "local_overlap_metrics.jsonl").open("w") as f:
        for row in aggregates:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    # Equal-weight sequence windows, with separate per-layer and all-layer summaries.
    grouped = defaultdict(list)
    for row in frequency_rows:
        for layer in (row["layer"], "all"):
            grouped[(row["selection_mode"], row["keep_frac"], layer)].append(row)
    frequency_summary = []
    for (mode, frac, layer), items in grouped.items():
        row = dict(selection_mode=mode, keep_frac=frac, layer=layer, num_windows=len({item["sequence_id"] for item in items}))
        for name in items[0]:
            if name in {"selection_mode", "keep_frac", "sequence_id", "layer"}:
                continue
            values = [item[name] for item in items if isinstance(item[name], (int, float))]
            row[name] = sum(values) / len(values) if values else None
        frequency_summary.append(row)
    with (output_dir / "global_frequency_metrics.jsonl").open("w") as f:
        for row in frequency_summary:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    with (output_dir / "results.csv").open("w", newline="") as f:
        if aggregates:
            keys = list(dict.fromkeys(key for row in aggregates for key in row))
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(aggregates)
    return dict(schema_version=2, completed_sequences=sequence_id, timings=timings, elapsed_seconds=time.perf_counter() - started,
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                frequency_results=frequency_summary, results=aggregates)


def main() -> None:
    args = parse_args()
    validate_args(args)
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; refusing silent CPU fallback.")
    device = torch.device(args.device)
    dtype = common_modeling.torch_dtype(args.dtype, device)
    model_root = common_modeling.expand_path(args.model_root)
    model_path = common_modeling.resolve_model_path(model_root, args.model)
    model_name = common_modeling.output_model_name(args.model, model_path)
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
    if getattr(config, "model_type", None) != "opt":
        raise ValueError(f"This temporal locality experiment is OPT-only, got model_type={config.model_type!r}.")
    model.to(device)
    model.eval()

    if args.frequency_windows is not None or args.selection_modes != ["post_relu_topk"]:
        if getattr(config, "activation_function", None) != "relu":
            raise ValueError("Selection comparison requires an OPT model with ReLU activation.")
        torch.manual_seed(args.seed)
        if args.frequency_windows is not None:
            from experiments.decode_sparsity.temporal_frequency import run_positive_frequency
            comparison = run_positive_frequency(model, dataloader, args, device, output_dir)
        else:
            comparison = run_selection_comparison(model, dataloader, args, device, output_dir)
        dataset_root = common_modeling.expand_path(args.c4_root if args.dataset == "c4" else args.wikitext_root)
        if args.dataset == "c4":
            directory = dataset_root if dataset_root.name == "en" else dataset_root / "en"
            data_files = sorted(directory.glob(f"c4-{'train' if args.split == 'train' else 'validation'}.*.json.gz"))[:args.c4_shards]
        else:
            data_files = sorted((dataset_root / args.wikitext_variant).glob(f"{args.split}-*.parquet"))
        source_files = [Path(__file__), Path(__file__).with_name("temporal_metrics.py")]
        if args.frequency_windows is not None:
            source_files.append(Path(__file__).with_name("temporal_frequency.py"))
        comparison.update(args=vars(args), model_name=model_name, model_path=str(model_path), model_type=config.model_type,
                          num_layers=config.num_hidden_layers, mlp_target_dim=config.ffn_dim,
                          effective_dtype=str(dtype).replace("torch.", ""), device=str(device),
                          cache_policy="dense_cache_current_token", torch_version=torch.__version__, torch_git_version=torch.version.git_version,
                          python_version=platform.python_version(), cuda_version=torch.version.cuda,
                          gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                          dataset_files=[str(path) for path in data_files], token_blocks_sha256=hashlib.sha256(blocks.numpy().tobytes()).hexdigest(),
                          source_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files})
        (output_dir / "summary.json").write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"completed_sequences": comparison["completed_sequences"], "elapsed_seconds": comparison["elapsed_seconds"], "timings": comparison["timings"]}, indent=2))
        print(f"Wrote temporal metrics to {output_dir}")
        return

    tracker = run_temporal_locality(model, dataloader, args, device)
    local_rows = [
        stat.as_dict(model_name, args.dataset, args.split)
        for _, stat in sorted(tracker.local.items(), key=lambda item: (item[0][0], item[0][1], item[0][2], item[0][3]))
    ]
    frequency_rows = [
        stat.as_dict(model_name, args.dataset, args.split)
        for _, stat in sorted(tracker.frequency.items(), key=lambda item: (item[0][0], item[0][1], item[0][2]))
    ]
    rows = result_rows(local_rows, frequency_rows, args, model_name, getattr(config, "model_type", ""))
    summary = {
        "args": vars(args),
        "model_path": str(model_path),
        "model_name": model_name,
        "model_type": getattr(config, "model_type", None),
        "cache_policy": "dense_cache_current_token",
        "effective_dtype": str(dtype).replace("torch.", ""),
        "device": str(device),
        "num_layers": int(config.num_hidden_layers),
        "num_attention_heads": int(config.num_attention_heads),
        "mlp_target_dim": int(config.ffn_dim),
        "local_metric_means_by_kind": {
            "overlap_recall": mean_by_key(local_rows, "overlap_recall"),
            "jaccard": mean_by_key(local_rows, "jaccard"),
            "overlap_lift": mean_by_key(local_rows, "overlap_lift"),
        },
        "frequency_metric_means_by_kind": {
            "always_on_rate": mean_by_key(frequency_rows, "always_on_rate"),
            "never_on_rate": mean_by_key(frequency_rows, "never_on_rate"),
            "unique_selected_fraction": mean_by_key(frequency_rows, "unique_selected_fraction"),
            "mean_frequency": mean_by_key(frequency_rows, "mean_frequency"),
        },
        "results": rows,
    }
    write_outputs(output_dir, summary, local_rows, frequency_rows, rows)
    print(json.dumps({"results": rows}, indent=2, sort_keys=True))
    print(f"Wrote temporal locality metrics to {output_dir}")


if __name__ == "__main__":
    main()
