from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch


Kind = Literal["mlp", "attn"]


def _validate_keep_frac(keep_frac: float) -> None:
    if keep_frac <= 0.0 or keep_frac > 1.0:
        raise ValueError(f"keep_frac must be in (0, 1], got {keep_frac}.")


def _topk_count(num_units: int, keep_frac: float) -> int:
    _validate_keep_frac(keep_frac)
    if keep_frac >= 1.0:
        return num_units
    return max(1, min(num_units, int(round(num_units * keep_frac))))


def _safe_probs(importance: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    totals = importance.sum(dim=-1)
    denom = totals.clamp_min(eps).unsqueeze(-1)
    probs = importance / denom
    return probs, totals


def token_coverage(importance: torch.Tensor, keep_frac: float, eps: float = 1e-12) -> torch.Tensor:
    num_units = importance.shape[-1]
    keep = _topk_count(num_units, keep_frac)
    totals = importance.sum(dim=-1).clamp_min(eps)
    if keep == num_units:
        return torch.ones_like(totals)
    selected = importance.topk(keep, dim=-1).values.sum(dim=-1)
    return selected / totals


def token_normalized_entropy(importance: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    num_units = importance.shape[-1]
    if num_units <= 1:
        return torch.zeros(importance.shape[0], device=importance.device, dtype=importance.dtype)
    probs, totals = _safe_probs(importance, eps)
    entropy = -(probs * (probs.clamp_min(eps).log())).sum(dim=-1)
    normalized = entropy / torch.log(torch.tensor(float(num_units), device=importance.device, dtype=importance.dtype))
    return torch.where(totals > 0, normalized, torch.zeros_like(normalized))


def token_effective_count(importance: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    probs, totals = _safe_probs(importance, eps)
    entropy = -(probs * (probs.clamp_min(eps).log())).sum(dim=-1)
    effective = entropy.exp()
    return torch.where(totals > 0, effective, torch.zeros_like(effective))


def token_gini(importance: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    num_units = importance.shape[-1]
    if num_units <= 1:
        return torch.zeros(importance.shape[0], device=importance.device, dtype=importance.dtype)

    sorted_values = importance.sort(dim=-1).values
    totals = sorted_values.sum(dim=-1)
    index = torch.arange(1, num_units + 1, device=importance.device, dtype=importance.dtype)
    numerator = ((2.0 * index - num_units - 1.0) * sorted_values).sum(dim=-1)
    gini = numerator / (float(num_units) * totals.clamp_min(eps))
    return torch.where(totals > 0, gini.clamp_min(0.0), torch.zeros_like(gini))


@dataclass
class ComponentAccumulator:
    kind: Kind
    layer: int
    keep_fracs: list[float]
    near_zero_eps: float = 1e-6
    eps: float = 1e-12
    num_units: int | None = None
    token_count: int = 0
    element_count: int = 0
    importance_sum: float = 0.0
    coverage_sums: dict[float, float] = field(default_factory=dict)
    top1_share_sum: float = 0.0
    normalized_entropy_sum: float = 0.0
    effective_count_sum: float = 0.0
    gini_sum: float = 0.0
    zero_count: int = 0
    near_zero_count: int = 0

    def __post_init__(self) -> None:
        self.keep_fracs = sorted(set(float(frac) for frac in self.keep_fracs))
        for frac in self.keep_fracs:
            _validate_keep_frac(frac)
        self.coverage_sums = {frac: 0.0 for frac in self.keep_fracs}

    def update(self, importance: torch.Tensor) -> None:
        if importance.ndim != 2:
            raise ValueError(f"importance must be [tokens, units], got shape {tuple(importance.shape)}.")

        scores = importance.detach().float().abs()
        tokens, units = scores.shape
        if tokens == 0:
            return
        if self.num_units is None:
            self.num_units = units
        elif self.num_units != units:
            raise ValueError(f"Layer {self.layer} unit count changed from {self.num_units} to {units}.")

        totals = scores.sum(dim=-1)
        top1 = scores.max(dim=-1).values / totals.clamp_min(self.eps)
        top1 = torch.where(totals > 0, top1, torch.zeros_like(top1))
        entropy = token_normalized_entropy(scores, self.eps)
        effective = token_effective_count(scores, self.eps)
        gini = token_gini(scores, self.eps)

        for frac in self.keep_fracs:
            self.coverage_sums[frac] += float(token_coverage(scores, frac, self.eps).sum().item())

        self.token_count += int(tokens)
        self.element_count += int(scores.numel())
        self.importance_sum += float(scores.sum().item())
        self.top1_share_sum += float(top1.sum().item())
        self.normalized_entropy_sum += float(entropy.sum().item())
        self.effective_count_sum += float(effective.sum().item())
        self.gini_sum += float(gini.sum().item())

        if self.kind == "mlp":
            self.zero_count += int((scores == 0).sum().item())
            self.near_zero_count += int((scores <= self.near_zero_eps).sum().item())

    def rows(self, model: str, dataset: str, split: str) -> list[dict]:
        if self.token_count == 0:
            return []
        units = int(self.num_units or 0)
        effective_count = self.effective_count_sum / self.token_count
        base = {
            "model": model,
            "dataset": dataset,
            "split": split,
            "kind": self.kind,
            "layer": self.layer,
            "num_tokens": self.token_count,
            "num_units": units,
            "importance_sum_mean": self.importance_sum / self.token_count,
            "top1_share": self.top1_share_sum / self.token_count,
            "normalized_entropy": self.normalized_entropy_sum / self.token_count,
            "effective_count": effective_count,
            "effective_fraction": effective_count / units if units > 0 else 0.0,
            "gini": self.gini_sum / self.token_count,
        }
        if self.kind == "mlp":
            base["zero_ratio"] = self.zero_count / self.element_count if self.element_count else 0.0
            base["near_zero_ratio"] = self.near_zero_count / self.element_count if self.element_count else 0.0
        else:
            base["zero_ratio"] = ""
            base["near_zero_ratio"] = ""

        rows = []
        for frac in self.keep_fracs:
            row = dict(base)
            row["keep_frac"] = frac
            row["coverage"] = self.coverage_sums[frac] / self.token_count
            rows.append(row)
        return rows


def aggregate_rows(layer_rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str, float, str], list[dict]] = {}
    for row in layer_rows:
        key = (
            str(row["model"]),
            str(row["kind"]),
            float(row["keep_frac"]),
            str(row.get("attn_granularity", "")),
        )
        groups.setdefault(key, []).append(row)

    results = []
    for (model, kind, keep_frac, attn_granularity), rows in sorted(
        groups.items(), key=lambda item: (item[0][0], item[0][1], item[0][2], item[0][3])
    ):
        total_tokens = sum(int(row["num_tokens"]) for row in rows)
        total_units = sum(int(row["num_units"]) for row in rows)
        result = {
            "model": model,
            "dataset": rows[0]["dataset"],
            "split": rows[0]["split"],
            "kind": kind,
            "keep_frac": keep_frac,
            "attn_granularity": attn_granularity,
            "num_layers": len(rows),
            "num_tokens_per_layer": total_tokens / len(rows),
            "num_units_mean": total_units / len(rows),
        }
        for field_name in [
            "coverage",
            "top1_share",
            "normalized_entropy",
            "effective_count",
            "effective_fraction",
            "gini",
            "importance_sum_mean",
        ]:
            result[field_name] = sum(float(row[field_name]) for row in rows) / len(rows)

        if kind == "mlp":
            result["zero_ratio"] = sum(float(row["zero_ratio"]) for row in rows) / len(rows)
            result["near_zero_ratio"] = sum(float(row["near_zero_ratio"]) for row in rows) / len(rows)
        else:
            result["zero_ratio"] = ""
            result["near_zero_ratio"] = ""
        results.append(result)
    return results
