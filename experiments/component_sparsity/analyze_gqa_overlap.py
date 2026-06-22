from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTEXT_DIR = REPO_ROOT / "experiments" / "contextual_sparsity"
for path in (REPO_ROOT, CONTEXT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from experiments.common import modeling as common_modeling  # noqa: E402
from experiments.common.adapters import AttentionSpec, get_model_adapter  # noqa: E402
from experiments.common.hooks import HookHandleGroup  # noqa: E402
from experiments.common.targets import AttentionKVGroupTarget, AttentionQueryHeadTarget, topk_mask  # noqa: E402
from data import build_token_blocks, make_dataloader  # noqa: E402


@dataclass
class OverlapAccumulator:
    layer: int
    group_size: int
    num_tokens: int = 0
    total_heads: float = 0.0
    query_drop_heads: float = 0.0
    kv_drop_heads: float = 0.0
    drop_intersection_heads: float = 0.0
    drop_union_heads: float = 0.0
    keep_intersection_heads: float = 0.0
    keep_union_heads: float = 0.0
    agreement_heads: float = 0.0
    total_importance: float = 0.0
    query_drop_importance: float = 0.0
    kv_drop_importance: float = 0.0
    common_drop_importance: float = 0.0
    kv_drop_groups: float = 0.0
    kv_keep_groups: float = 0.0
    query_drop_heads_in_kv_drop_groups: float = 0.0
    query_drop_heads_in_kv_keep_groups: float = 0.0
    kv_drop_groups_with_any_query_drop: float = 0.0
    kv_drop_groups_with_all_query_drop: float = 0.0
    corr_n: float = 0.0
    corr_x_sum: float = 0.0
    corr_y_sum: float = 0.0
    corr_x2_sum: float = 0.0
    corr_y2_sum: float = 0.0
    corr_xy_sum: float = 0.0

    def update(self, query_scores: torch.Tensor, query_keep: torch.Tensor, kv_keep: torch.Tensor) -> None:
        if query_scores.ndim != 3:
            raise ValueError(f"query_scores must be [batch, seq, heads], got {tuple(query_scores.shape)}")
        if kv_keep.ndim != 3:
            raise ValueError(f"kv_keep must be [batch, seq, kv_heads], got {tuple(kv_keep.shape)}")

        bsz, seq_len, num_heads = query_scores.shape
        num_kv_heads = kv_keep.shape[-1]
        expected_heads = num_kv_heads * self.group_size
        if num_heads != expected_heads:
            raise ValueError(f"num_heads={num_heads} does not match kv_heads*group_size={expected_heads}")

        kv_keep_heads = kv_keep.unsqueeze(-1).expand(bsz, seq_len, num_kv_heads, self.group_size).reshape(
            bsz, seq_len, num_heads
        )
        query_drop = ~query_keep
        kv_drop_heads = ~kv_keep_heads
        query_keep_groups = query_drop.view(bsz, seq_len, num_kv_heads, self.group_size)
        query_drop_count_by_group = query_keep_groups.float().sum(dim=-1)
        kv_drop_groups = ~kv_keep

        drop_intersection = query_drop & kv_drop_heads
        drop_union = query_drop | kv_drop_heads
        keep_intersection = query_keep & kv_keep_heads
        keep_union = query_keep | kv_keep_heads

        scores = query_scores.float()
        self.num_tokens += int(bsz * seq_len)
        self.total_heads += float(query_drop.numel())
        self.query_drop_heads += float(query_drop.sum().item())
        self.kv_drop_heads += float(kv_drop_heads.sum().item())
        self.drop_intersection_heads += float(drop_intersection.sum().item())
        self.drop_union_heads += float(drop_union.sum().item())
        self.keep_intersection_heads += float(keep_intersection.sum().item())
        self.keep_union_heads += float(keep_union.sum().item())
        self.agreement_heads += float((query_keep == kv_keep_heads).sum().item())

        self.total_importance += float(scores.sum().item())
        self.query_drop_importance += float(scores.masked_select(query_drop).sum().item())
        self.kv_drop_importance += float(scores.masked_select(kv_drop_heads).sum().item())
        self.common_drop_importance += float(scores.masked_select(drop_intersection).sum().item())

        kv_drop_count = float(kv_drop_groups.sum().item())
        kv_keep_count = float(kv_keep.sum().item())
        self.kv_drop_groups += kv_drop_count
        self.kv_keep_groups += kv_keep_count
        self.query_drop_heads_in_kv_drop_groups += float(
            query_drop_count_by_group.masked_select(kv_drop_groups).sum().item()
        )
        self.query_drop_heads_in_kv_keep_groups += float(query_drop_count_by_group.masked_select(kv_keep).sum().item())
        self.kv_drop_groups_with_any_query_drop += float(
            (kv_drop_groups & (query_drop_count_by_group > 0)).sum().item()
        )
        self.kv_drop_groups_with_all_query_drop += float(
            (kv_drop_groups & (query_drop_count_by_group == self.group_size)).sum().item()
        )

        x = kv_drop_groups.float().reshape(-1)
        y = (query_drop_count_by_group.float() / float(self.group_size)).reshape(-1)
        self.corr_n += float(x.numel())
        self.corr_x_sum += float(x.sum().item())
        self.corr_y_sum += float(y.sum().item())
        self.corr_x2_sum += float((x * x).sum().item())
        self.corr_y2_sum += float((y * y).sum().item())
        self.corr_xy_sum += float((x * y).sum().item())

    @staticmethod
    def _safe_div(num: float, den: float) -> float:
        return num / den if den > 0.0 else 0.0

    def _pearson(self) -> float:
        n = self.corr_n
        if n <= 1:
            return 0.0
        cov = self.corr_xy_sum - self.corr_x_sum * self.corr_y_sum / n
        var_x = self.corr_x2_sum - self.corr_x_sum * self.corr_x_sum / n
        var_y = self.corr_y2_sum - self.corr_y_sum * self.corr_y_sum / n
        denom = math.sqrt(max(var_x, 0.0) * max(var_y, 0.0))
        return cov / denom if denom > 0.0 else 0.0

    def row(self, model: str, dataset: str, split: str, query_keep_frac: float, kv_keep_frac: float) -> dict:
        query_drop_frac = self._safe_div(self.query_drop_heads, self.total_heads)
        kv_drop_head_frac = self._safe_div(self.kv_drop_heads, self.total_heads)
        random_intersection_frac = query_drop_frac * kv_drop_head_frac
        random_jaccard = self._safe_div(
            random_intersection_frac,
            query_drop_frac + kv_drop_head_frac - random_intersection_frac,
        )
        drop_jaccard = self._safe_div(self.drop_intersection_heads, self.drop_union_heads)
        query_drop_recall = self._safe_div(self.drop_intersection_heads, self.query_drop_heads)
        kv_drop_recall = self._safe_div(self.drop_intersection_heads, self.kv_drop_heads)
        return {
            "model": model,
            "dataset": dataset,
            "split": split,
            "layer": self.layer,
            "query_keep_frac": query_keep_frac,
            "kv_keep_frac": kv_keep_frac,
            "num_tokens": self.num_tokens,
            "group_size": self.group_size,
            "query_drop_frac": query_drop_frac,
            "kv_drop_head_frac": kv_drop_head_frac,
            "drop_intersection_frac": self._safe_div(self.drop_intersection_heads, self.total_heads),
            "drop_jaccard": drop_jaccard,
            "drop_overlap_over_query_drop": query_drop_recall,
            "drop_overlap_over_kv_drop": kv_drop_recall,
            "drop_jaccard_random_baseline": random_jaccard,
            "drop_overlap_random_baseline": kv_drop_head_frac,
            "drop_overlap_lift": self._safe_div(query_drop_recall, kv_drop_head_frac),
            "drop_jaccard_lift": self._safe_div(drop_jaccard, random_jaccard),
            "keep_jaccard": self._safe_div(self.keep_intersection_heads, self.keep_union_heads),
            "mask_agreement": self._safe_div(self.agreement_heads, self.total_heads),
            "query_drop_importance_frac": self._safe_div(self.query_drop_importance, self.total_importance),
            "kv_drop_importance_frac": self._safe_div(self.kv_drop_importance, self.total_importance),
            "common_drop_importance_frac": self._safe_div(self.common_drop_importance, self.total_importance),
            "common_drop_importance_over_query_drop": self._safe_div(
                self.common_drop_importance, self.query_drop_importance
            ),
            "common_drop_importance_over_kv_drop": self._safe_div(self.common_drop_importance, self.kv_drop_importance),
            "mean_query_drops_per_kv_dropped_group": self._safe_div(
                self.query_drop_heads_in_kv_drop_groups, self.kv_drop_groups
            ),
            "mean_query_drops_per_kv_kept_group": self._safe_div(
                self.query_drop_heads_in_kv_keep_groups, self.kv_keep_groups
            ),
            "kv_dropped_group_any_query_drop": self._safe_div(
                self.kv_drop_groups_with_any_query_drop, self.kv_drop_groups
            ),
            "kv_dropped_group_all_query_drop": self._safe_div(
                self.kv_drop_groups_with_all_query_drop, self.kv_drop_groups
            ),
            "kv_drop_vs_query_drop_group_corr": self._pearson(),
        }


class GQAOverlapCollector:
    def __init__(self, model: torch.nn.Module, query_keep_frac: float, kv_keep_frac: float):
        self.model = model
        self.adapter = get_model_adapter(model)
        self.query_keep_frac = query_keep_frac
        self.kv_keep_frac = kv_keep_frac
        self.handles = HookHandleGroup()
        self.accumulators: dict[int, OverlapAccumulator] = {}

    def __enter__(self):
        for layer_idx, layer in enumerate(self.adapter.decoder_layers()):
            attn_spec = self.adapter.attention_output(layer)
            if attn_spec.num_key_value_groups <= 1:
                raise RuntimeError(
                    "GQA overlap requires num_key_value_groups > 1; "
                    f"got {attn_spec.num_key_value_groups} at layer {layer_idx}."
                )
            self.accumulators[layer_idx] = OverlapAccumulator(
                layer=layer_idx,
                group_size=attn_spec.num_key_value_groups,
            )
            self.handles.append(attn_spec.projection.register_forward_pre_hook(self._make_hook(layer_idx, attn_spec)))
        return self

    def __exit__(self, exc_type, exc, tb):
        self.handles.remove_all()
        return False

    def _make_hook(self, layer_idx: int, attn_spec: AttentionSpec):
        accumulator = self.accumulators[layer_idx]

        def hook(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            with torch.no_grad():
                query_scores = AttentionQueryHeadTarget.importance(
                    hidden, attn_spec.num_heads, attn_spec.head_dim, layer_idx
                )
                kv_scores = AttentionKVGroupTarget.importance(
                    hidden,
                    attn_spec.num_heads,
                    attn_spec.num_key_value_heads,
                    attn_spec.head_dim,
                    layer_idx,
                )
                query_keep = topk_mask(query_scores, self.query_keep_frac)
                kv_keep = topk_mask(kv_scores, self.kv_keep_frac)
                accumulator.update(query_scores, query_keep, kv_keep)
            return None

        return hook

    def rows(self, model: str, dataset: str, split: str) -> list[dict]:
        return [
            accumulator.row(model, dataset, split, self.query_keep_frac, self.kv_keep_frac)
            for _, accumulator in sorted(self.accumulators.items())
        ]


def aggregate_rows(layer_rows: list[dict]) -> dict:
    if not layer_rows:
        return {}
    weighted_fields = [
        "query_drop_frac",
        "kv_drop_head_frac",
        "drop_intersection_frac",
        "drop_jaccard",
        "drop_overlap_over_query_drop",
        "drop_overlap_over_kv_drop",
        "drop_jaccard_random_baseline",
        "drop_overlap_random_baseline",
        "drop_overlap_lift",
        "drop_jaccard_lift",
        "keep_jaccard",
        "mask_agreement",
        "query_drop_importance_frac",
        "kv_drop_importance_frac",
        "common_drop_importance_frac",
        "common_drop_importance_over_query_drop",
        "common_drop_importance_over_kv_drop",
        "mean_query_drops_per_kv_dropped_group",
        "mean_query_drops_per_kv_kept_group",
        "kv_dropped_group_any_query_drop",
        "kv_dropped_group_all_query_drop",
        "kv_drop_vs_query_drop_group_corr",
    ]
    result = {
        "model": layer_rows[0]["model"],
        "dataset": layer_rows[0]["dataset"],
        "split": layer_rows[0]["split"],
        "query_keep_frac": layer_rows[0]["query_keep_frac"],
        "kv_keep_frac": layer_rows[0]["kv_keep_frac"],
        "num_layers": len(layer_rows),
        "num_tokens_per_layer": sum(int(row["num_tokens"]) for row in layer_rows) / len(layer_rows),
        "group_size": layer_rows[0]["group_size"],
    }
    for field in weighted_fields:
        result[field] = sum(float(row[field]) for row in layer_rows) / len(layer_rows)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare GQA query-head and KV-group oracle mask overlap.")
    parser.add_argument("--model", default="/home/yang/models/Meta-Llama-3-8B")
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
    parser.add_argument("--query-keep-frac", type=float, default=0.75)
    parser.add_argument("--kv-keep-frac", type=float, default=0.75)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    parser.add_argument("--output-dir", default="outputs/gqa_overlap")
    return parser.parse_args()


def write_outputs(output_dir: Path, summary: dict, layer_rows: list[dict], result_row: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    if result_row:
        with (output_dir / "results.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(result_row.keys()))
            writer.writeheader()
            writer.writerow(result_row)

    if layer_rows:
        with (output_dir / "layer_stats.jsonl").open("w") as f:
            for row in layer_rows:
                f.write(json.dumps(row, sort_keys=True) + "\n")


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    dtype = common_modeling.torch_dtype(args.dtype, device)
    model_root = common_modeling.expand_path(args.model_root)
    model_path = common_modeling.resolve_model_path(model_root, args.model)
    model_name = common_modeling.output_model_name(args.model, model_path)
    output_dir = common_modeling.expand_path(args.output_dir) / model_name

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

        with GQAOverlapCollector(model, args.query_keep_frac, args.kv_keep_frac) as collector:
            for (input_ids,) in tqdm(dataloader, desc=f"{model_name} overlap", leave=False):
                model(input_ids=input_ids.to(device), use_cache=False)

        layer_rows = collector.rows(model_name, args.dataset, args.split)
        result_row = aggregate_rows(layer_rows)
        summary = {
            "args": vars(args),
            "model": model_name,
            "model_path": str(model_path),
            "model_type": getattr(config, "model_type", None),
            "adapter_name": adapter.adapter_name,
            "num_layers": adapter.num_layers(),
            "num_attention_heads": adapter.num_attention_heads(),
            "num_key_value_heads": adapter.num_key_value_heads(),
            "num_key_value_groups": adapter.num_key_value_groups(),
            "device": str(device),
            "effective_dtype": str(dtype).replace("torch.", ""),
            "result": result_row,
        }
        write_outputs(output_dir, summary, layer_rows, result_row)
        print(json.dumps(result_row, indent=2, sort_keys=True))
        print(f"Wrote GQA overlap results to {output_dir}")
    finally:
        if "model" in locals():
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
