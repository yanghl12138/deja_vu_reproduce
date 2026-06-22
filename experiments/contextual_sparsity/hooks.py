from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from experiments.common.adapters import AttentionSpec, get_model_adapter
from experiments.common.hooks import HookHandleGroup
from experiments.common.targets import (
    AttentionGranularity,
    AttentionKVGroupTarget,
    AttentionQueryHeadTarget,
    MLPIntermediateTarget,
    replace_first_input,
    selected_unit_count,
    topk_mask_with_keep,
)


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
    return topk_mask_with_keep(scores, keep_frac)


def _selected_unit_count(mask: torch.Tensor, keep: int) -> int:
    return selected_unit_count(mask, keep)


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


def find_mlp_down_projection(layer: nn.Module) -> nn.Module:
    if hasattr(layer, "fc2"):
        return layer.fc2
    mlp = getattr(layer, "mlp", None)
    if mlp is not None and hasattr(mlp, "down_proj"):
        return mlp.down_proj
    if hasattr(layer, "down_proj"):
        return layer.down_proj
    raise RuntimeError(f"Unsupported MLP structure in layer {type(layer).__name__}.")


def find_attention_output_projection(layer: nn.Module) -> tuple[nn.Module, nn.Module]:
    attn = getattr(layer, "self_attn", None)
    if attn is None:
        raise RuntimeError(f"Unsupported attention structure in layer {type(layer).__name__}: no self_attn.")
    if hasattr(attn, "out_proj"):
        return attn.out_proj, attn
    if hasattr(attn, "o_proj"):
        return attn.o_proj, attn
    raise RuntimeError(f"Unsupported attention projection in layer {type(layer).__name__}.")


def attention_shape(attn: nn.Module, config=None) -> tuple[int, int]:
    num_heads = getattr(attn, "num_heads", None)
    if num_heads is None:
        num_heads = getattr(attn, "num_attention_heads", None)
    if num_heads is None and config is not None:
        num_heads = getattr(config, "num_attention_heads", None)
    if num_heads is None:
        raise RuntimeError(f"Could not infer attention head count for {type(attn).__name__}.")

    head_dim = getattr(attn, "head_dim", None)
    if head_dim is None:
        hidden_size = getattr(attn, "hidden_size", None)
        if hidden_size is None and config is not None:
            hidden_size = getattr(config, "hidden_size", None)
        if hidden_size is None and config is not None:
            hidden_size = getattr(config, "word_embed_proj_dim", None)
        if hidden_size is None:
            raise RuntimeError(f"Could not infer hidden size for {type(attn).__name__}.")
        head_dim = int(hidden_size) // int(num_heads)
    return int(num_heads), int(head_dim)


def is_opt_model(model: nn.Module) -> bool:
    config = getattr(model, "config", None)
    return getattr(config, "model_type", None) == "opt"


class OracleMaskRecorder:
    """Record dense-forward oracle masks and per-layer coverage statistics."""

    def __init__(
        self,
        model: nn.Module,
        mode: str,
        mlp_keep_frac: float,
        attn_keep_frac: float,
        attn_granularity: AttentionGranularity = "query_head",
    ):
        self.model = model
        self.adapter = get_model_adapter(model)
        self.mode = mode
        self.mlp_keep_frac = mlp_keep_frac
        self.attn_keep_frac = attn_keep_frac
        self.attn_granularity = attn_granularity
        self.handles = HookHandleGroup()
        self.masks: dict[MaskKey, torch.Tensor] = {}
        self.stats: dict[MaskKey, LayerStat] = {}

    def __enter__(self):
        layers = self.adapter.decoder_layers()
        opt_model = self.adapter.model_type == "opt"
        for layer_idx, layer in enumerate(layers):
            if self.mode in {"mlp", "both"}:
                self.stats[("mlp", layer_idx)] = LayerStat("mlp", layer_idx, self.mlp_keep_frac)
                if opt_model:
                    self.handles.append(layer.fc1.register_forward_hook(self._make_opt_mlp_hook(layer_idx, layer)))
                else:
                    mlp_target = self.adapter.mlp_importance_target(layer)
                    self.handles.append(mlp_target.module.register_forward_pre_hook(self._make_mlp_hook(layer_idx)))

            if self.mode in {"attn", "both"}:
                self.stats[("attn", layer_idx)] = LayerStat("attn", layer_idx, self.attn_keep_frac)
                attn_spec = self.adapter.attention_output(layer)
                self.handles.append(
                    attn_spec.projection.register_forward_pre_hook(self._make_attn_hook(layer_idx, attn_spec))
                )

        return self

    def __exit__(self, exc_type, exc, tb):
        self.handles.remove_all()
        return False

    def _make_opt_mlp_hook(self, layer_idx: int, layer: nn.Module):
        stat = self.stats[("mlp", layer_idx)]

        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            with torch.no_grad():
                scores = MLPIntermediateTarget.opt_importance_from_fc1_output(layer, output)
                mask, keep = _topk_mask(scores, self.mlp_keep_frac)
                selected = scores.masked_select(mask).sum().item()
                total = scores.sum().item()
                stat.add(
                    selected_units=_selected_unit_count(mask, keep),
                    total_units=mask.numel(),
                    selected_importance=selected,
                    total_importance=total,
                )
                self.masks[("mlp", layer_idx)] = mask.detach()
            return output

        return hook

    def _make_mlp_hook(self, layer_idx: int):
        stat = self.stats[("mlp", layer_idx)]

        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            with torch.no_grad():
                scores = MLPIntermediateTarget.down_projection_importance(hidden)
                mask, keep = _topk_mask(scores, self.mlp_keep_frac)
                selected = scores.masked_select(mask).sum().item()
                total = scores.sum().item()
                stat.add(
                    selected_units=_selected_unit_count(mask, keep),
                    total_units=mask.numel(),
                    selected_importance=selected,
                    total_importance=total,
                )
                self.masks[("mlp", layer_idx)] = mask.detach()
            return None

        return hook

    def _make_attn_hook(self, layer_idx: int, attn_spec: AttentionSpec):
        stat = self.stats[("attn", layer_idx)]

        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            with torch.no_grad():
                if self.attn_granularity == "kv_group":
                    scores = AttentionKVGroupTarget.importance(
                        hidden,
                        attn_spec.num_heads,
                        attn_spec.num_key_value_heads,
                        attn_spec.head_dim,
                        layer_idx,
                    )
                else:
                    scores = AttentionQueryHeadTarget.importance(
                        hidden, attn_spec.num_heads, attn_spec.head_dim, layer_idx
                    )
                mask, keep = _topk_mask(scores, self.attn_keep_frac)
                selected = scores.masked_select(mask).sum().item()
                total = scores.sum().item()
                stat.add(
                    selected_units=_selected_unit_count(mask, keep),
                    total_units=mask.numel(),
                    selected_importance=selected,
                    total_importance=total,
                )
                self.masks[("attn", layer_idx)] = mask.detach()
            return None

        return hook


class OracleMaskApplier:
    """Apply masks recorded from the matching dense forward."""

    def __init__(
        self,
        model: nn.Module,
        mode: str,
        masks: dict[MaskKey, torch.Tensor],
        attn_granularity: AttentionGranularity = "query_head",
    ):
        self.model = model
        self.adapter = get_model_adapter(model)
        self.mode = mode
        self.masks = masks
        self.attn_granularity = attn_granularity
        self.handles = HookHandleGroup()

    def __enter__(self):
        layers = self.adapter.decoder_layers()
        opt_model = self.adapter.model_type == "opt"
        for layer_idx, layer in enumerate(layers):
            if self.mode in {"mlp", "both"}:
                if opt_model:
                    self.handles.append(layer.fc1.register_forward_hook(self._make_opt_mlp_hook(layer_idx)))
                else:
                    mlp_target = self.adapter.mlp_importance_target(layer)
                    self.handles.append(mlp_target.module.register_forward_pre_hook(self._make_mlp_hook(layer_idx)))

            if self.mode in {"attn", "both"}:
                attn_spec = self.adapter.attention_output(layer)
                self.handles.append(
                    attn_spec.projection.register_forward_pre_hook(self._make_attn_hook(layer_idx, attn_spec))
                )

        return self

    def __exit__(self, exc_type, exc, tb):
        self.handles.remove_all()
        return False

    def _make_opt_mlp_hook(self, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            mask = self.masks[("mlp", layer_idx)]
            return output * mask.to(device=output.device, dtype=output.dtype)

        return hook

    def _make_mlp_hook(self, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            mask = self.masks[("mlp", layer_idx)]
            masked = hidden * mask.to(device=hidden.device, dtype=hidden.dtype)
            return replace_first_input(inputs, masked)

        return hook

    def _make_attn_hook(self, layer_idx: int, attn_spec: AttentionSpec):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            mask = self.masks[("attn", layer_idx)].to(device=hidden.device, dtype=hidden.dtype)
            if self.attn_granularity == "kv_group":
                masked = AttentionKVGroupTarget.apply_mask(
                    hidden,
                    mask,
                    attn_spec.num_heads,
                    attn_spec.num_key_value_heads,
                    attn_spec.head_dim,
                    layer_idx,
                )
            else:
                masked = AttentionQueryHeadTarget.apply_mask(
                    hidden, mask, attn_spec.num_heads, attn_spec.head_dim, layer_idx
                )
            return replace_first_input(inputs, masked)

        return hook
