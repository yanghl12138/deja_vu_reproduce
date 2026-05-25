from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn


Kind = Literal["mlp", "attn"]
MaskKey = tuple[Kind, int]


@dataclass
class LayerStat:
    kind: Kind
    layer: int
    keep_frac: float
    selected_units: float = 0.0
    total_units: float = 0.0
    selected_importance: float = 0.0
    total_importance: float = 0.0

    def add(self, selected_units: int, total_units: int, selected_importance: float, total_importance: float) -> None:
        self.selected_units += float(selected_units)
        self.total_units += float(total_units)
        self.selected_importance += float(selected_importance)
        self.total_importance += float(total_importance)

    def merge(self, other: "LayerStat") -> None:
        self.selected_units += other.selected_units
        self.total_units += other.total_units
        self.selected_importance += other.selected_importance
        self.total_importance += other.total_importance

    def as_dict(self, model_name: str, run_id: str, loss_delta: float | None = None) -> dict:
        coverage = self.selected_importance / self.total_importance if self.total_importance > 0 else 1.0
        retained = self.selected_units / self.total_units if self.total_units > 0 else 1.0
        row = {
            "model": model_name,
            "run_id": run_id,
            "kind": self.kind,
            "layer": self.layer,
            "keep_frac": self.keep_frac,
            "retained_fraction": retained,
            "coverage": coverage,
            "selected_importance": self.selected_importance,
            "total_importance": self.total_importance,
        }
        if loss_delta is not None:
            row["run_loss_delta"] = loss_delta
        return row


def _topk_mask(scores: torch.Tensor, keep_frac: float) -> tuple[torch.Tensor, int]:
    dim = scores.shape[-1]
    if keep_frac >= 1.0:
        return torch.ones_like(scores, dtype=torch.bool), dim
    keep = max(1, min(dim, int(round(dim * keep_frac))))
    indices = scores.topk(keep, dim=-1).indices
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask.scatter_(-1, indices, True)
    return mask, keep


def merge_layer_stats(target: dict[MaskKey, LayerStat], source: dict[MaskKey, LayerStat]) -> None:
    for key, stat in source.items():
        if key not in target:
            target[key] = LayerStat(stat.kind, stat.layer, stat.keep_frac)
        target[key].merge(stat)


def layer_stats_as_rows(
    stats: dict[MaskKey, LayerStat],
    model_name: str,
    run_id: str,
    loss_delta: float | None = None,
) -> list[dict]:
    return [
        stat.as_dict(model_name=model_name, run_id=run_id, loss_delta=loss_delta)
        for _, stat in sorted(stats.items(), key=lambda item: (item[0][0], item[0][1]))
    ]


class OracleMaskRecorder:
    """Record dense-forward oracle masks and per-layer coverage statistics."""

    def __init__(self, model: nn.Module, mode: str, mlp_keep_frac: float, attn_keep_frac: float):
        self.model = model
        self.mode = mode
        self.mlp_keep_frac = mlp_keep_frac
        self.attn_keep_frac = attn_keep_frac
        self.handles: list[torch.utils.hooks.RemovableHandle] = []
        self.masks: dict[MaskKey, torch.Tensor] = {}
        self.stats: dict[MaskKey, LayerStat] = {}

    def __enter__(self):
        layers = self.model.model.decoder.layers
        for layer_idx, layer in enumerate(layers):
            if self.mode in {"mlp", "both"}:
                self.stats[("mlp", layer_idx)] = LayerStat("mlp", layer_idx, self.mlp_keep_frac)
                self.handles.append(layer.fc1.register_forward_hook(self._make_mlp_hook(layer_idx, layer)))

            if self.mode in {"attn", "both"}:
                self.stats[("attn", layer_idx)] = LayerStat("attn", layer_idx, self.attn_keep_frac)
                self.handles.append(layer.self_attn.out_proj.register_forward_pre_hook(self._make_attn_hook(layer_idx, layer)))

        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False

    def _make_mlp_hook(self, layer_idx: int, layer: nn.Module):
        stat = self.stats[("mlp", layer_idx)]

        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            with torch.no_grad():
                activated = layer.activation_fn(output.float())
                scores = activated.abs()
                mask, keep = _topk_mask(scores, self.mlp_keep_frac)
                selected = scores.masked_select(mask).sum().item()
                total = scores.sum().item()
                stat.add(
                    selected_units=mask.shape[0] * keep,
                    total_units=mask.numel(),
                    selected_importance=selected,
                    total_importance=total,
                )
                self.masks[("mlp", layer_idx)] = mask.detach()
            return output

        return hook

    def _make_attn_hook(self, layer_idx: int, layer: nn.Module):
        stat = self.stats[("attn", layer_idx)]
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
            heads = hidden.view(bsz, seq_len, num_heads, head_dim)
            with torch.no_grad():
                scores = heads.float().norm(dim=-1)
                mask, keep = _topk_mask(scores, self.attn_keep_frac)
                selected = scores.masked_select(mask).sum().item()
                total = scores.sum().item()
                stat.add(
                    selected_units=bsz * seq_len * keep,
                    total_units=bsz * seq_len * num_heads,
                    selected_importance=selected,
                    total_importance=total,
                )
                self.masks[("attn", layer_idx)] = mask.detach()
            return None

        return hook


class OracleMaskApplier:
    """Apply masks recorded from the matching dense forward."""

    def __init__(self, model: nn.Module, mode: str, masks: dict[MaskKey, torch.Tensor]):
        self.model = model
        self.mode = mode
        self.masks = masks
        self.handles: list[torch.utils.hooks.RemovableHandle] = []

    def __enter__(self):
        layers = self.model.model.decoder.layers
        for layer_idx, layer in enumerate(layers):
            if self.mode in {"mlp", "both"}:
                self.handles.append(layer.fc1.register_forward_hook(self._make_mlp_hook(layer_idx)))

            if self.mode in {"attn", "both"}:
                self.handles.append(layer.self_attn.out_proj.register_forward_pre_hook(self._make_attn_hook(layer_idx, layer)))

        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False

    def _make_mlp_hook(self, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            mask = self.masks[("mlp", layer_idx)]
            return output * mask.to(device=output.device, dtype=output.dtype)

        return hook

    def _make_attn_hook(self, layer_idx: int, layer: nn.Module):
        num_heads = int(layer.self_attn.num_heads)
        head_dim = int(layer.self_attn.head_dim)

        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            bsz, seq_len, _ = hidden.shape
            heads = hidden.view(bsz, seq_len, num_heads, head_dim)
            mask = self.masks[("attn", layer_idx)].to(device=heads.device, dtype=heads.dtype)
            masked = (heads * mask.unsqueeze(-1)).reshape(bsz, seq_len, num_heads * head_dim)
            return (masked,) + inputs[1:]

        return hook

