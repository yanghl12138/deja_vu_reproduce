from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import torch
from torch import nn

from dataset import topk_mask


MaskKey = tuple[str, int]


def _flatten_tokens(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(-1, x.shape[-1]).detach()


def _apply_token_mask(output: torch.Tensor, mask: torch.Tensor, layer_idx: int, label: str) -> torch.Tensor:
    if output.ndim == 2:
        if mask.shape != output.shape:
            raise RuntimeError(
                f"{label} MLP mask/token mismatch at layer {layer_idx}: "
                f"mask={tuple(mask.shape)}, output={tuple(output.shape)}"
            )
        return output * mask
    if output.ndim == 3:
        expected_tokens = output.shape[0] * output.shape[1]
        if mask.shape[0] != expected_tokens or mask.shape[-1] != output.shape[-1]:
            raise RuntimeError(
                f"{label} MLP mask/token mismatch at layer {layer_idx}: "
                f"mask={tuple(mask.shape)}, output={tuple(output.shape)}"
            )
        return output * mask.view(output.shape[0], output.shape[1], output.shape[-1])
    raise RuntimeError(f"{label} MLP output rank {output.ndim} is unsupported at layer {layer_idx}")


class PredictorDataCollector:
    """Collect per-layer predictor features and oracle importance scores."""

    def __init__(self, model: nn.Module, collect_mlp: bool = True, collect_attn: bool = True):
        self.model = model
        self.collect_mlp = collect_mlp
        self.collect_attn = collect_attn
        self.handles: list[torch.utils.hooks.RemovableHandle] = []
        self.mlp_features = defaultdict(list)
        self.mlp_importance = defaultdict(list)
        self.attn_features = defaultdict(list)
        self.attn_importance = defaultdict(list)

    def __enter__(self):
        layers = self.model.model.decoder.layers
        pre_ln = bool(self.model.config.do_layer_norm_before)
        for layer_idx, layer in enumerate(layers):
            if self.collect_attn:
                if pre_ln:
                    self.handles.append(
                        layer.self_attn_layer_norm.register_forward_pre_hook(self._make_attn_feature_hook(layer_idx))
                    )
                else:
                    self.handles.append(layer.register_forward_pre_hook(self._make_layer_input_attn_feature_hook(layer_idx)))
                self.handles.append(layer.self_attn.out_proj.register_forward_pre_hook(self._make_attn_importance_hook(layer_idx, layer)))

            if self.collect_mlp:
                if pre_ln:
                    self.handles.append(layer.final_layer_norm.register_forward_pre_hook(self._make_mlp_feature_hook(layer_idx)))
                else:
                    self.handles.append(layer.fc1.register_forward_pre_hook(self._make_mlp_feature_hook(layer_idx)))
                self.handles.append(layer.fc1.register_forward_hook(self._make_mlp_importance_hook(layer_idx, layer)))
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False

    def _make_attn_feature_hook(self, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            self.attn_features[layer_idx].append(_flatten_tokens(inputs[0]).cpu().to(torch.float16))
            return None

        return hook

    def _make_layer_input_attn_feature_hook(self, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            self.attn_features[layer_idx].append(_flatten_tokens(inputs[0]).cpu().to(torch.float16))
            return None

        return hook

    def _make_mlp_feature_hook(self, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            self.mlp_features[layer_idx].append(_flatten_tokens(inputs[0]).cpu().to(torch.float16))
            return None

        return hook

    def _make_mlp_importance_hook(self, layer_idx: int, layer: nn.Module):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            with torch.no_grad():
                importance = layer.activation_fn(output.float()).abs()
                self.mlp_importance[layer_idx].append(_flatten_tokens(importance).cpu().to(torch.float16))
            return output

        return hook

    def _make_attn_importance_hook(self, layer_idx: int, layer: nn.Module):
        num_heads = int(layer.self_attn.num_heads)
        head_dim = int(layer.self_attn.head_dim)

        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            bsz, seq_len, _ = hidden.shape
            heads = hidden.view(bsz, seq_len, num_heads, head_dim)
            importance = heads.float().norm(dim=-1)
            self.attn_importance[layer_idx].append(_flatten_tokens(importance).cpu().to(torch.float16))
            return None

        return hook


@dataclass
class MaskStats:
    selected: float = 0.0
    oracle: float = 0.0
    predicted: float = 0.0
    total_units: float = 0.0
    selected_importance: float = 0.0
    oracle_importance: float = 0.0
    predicted_importance: float = 0.0
    total_importance: float = 0.0

    def add(self, oracle_mask: torch.Tensor, pred_mask: torch.Tensor, importance: torch.Tensor) -> None:
        oracle = oracle_mask.bool()
        pred = pred_mask.bool()
        both = oracle & pred
        imp = importance.float()
        self.selected += both.sum().item()
        self.oracle += oracle.sum().item()
        self.predicted += pred.sum().item()
        self.total_units += oracle.numel()
        self.selected_importance += imp.masked_select(both).sum().item()
        self.oracle_importance += imp.masked_select(oracle).sum().item()
        self.predicted_importance += imp.masked_select(pred).sum().item()
        self.total_importance += imp.sum().item()

    def as_dict(self) -> dict[str, float]:
        return {
            "recall_at_k": self.selected / self.oracle if self.oracle else 1.0,
            "precision_at_k": self.selected / self.predicted if self.predicted else 1.0,
            "oracle_sparsity": self.oracle / self.total_units if self.total_units else 0.0,
            "predicted_sparsity": self.predicted / self.total_units if self.total_units else 0.0,
            "oracle_coverage": self.oracle_importance / self.total_importance if self.total_importance else 1.0,
            "predictor_coverage": self.predicted_importance / self.total_importance if self.total_importance else 1.0,
            "coverage_recall": self.selected_importance / self.oracle_importance if self.oracle_importance else 1.0,
        }


class OracleAndPredictorMaskRecorder:
    """Record oracle masks, predictor masks, and classification metrics during a dense pass."""

    def __init__(self, model: nn.Module, predictors: dict[MaskKey, nn.Module], mlp_keep_frac: float, attn_keep_frac: float):
        self.model = model
        self.predictors = predictors
        self.mlp_keep_frac = mlp_keep_frac
        self.attn_keep_frac = attn_keep_frac
        self.handles: list[torch.utils.hooks.RemovableHandle] = []
        self.features: dict[MaskKey, torch.Tensor] = {}
        self.oracle_masks: dict[MaskKey, torch.Tensor] = {}
        self.pred_masks: dict[MaskKey, torch.Tensor] = {}
        self.stats: dict[MaskKey, MaskStats] = defaultdict(MaskStats)

    def __enter__(self):
        layers = self.model.model.decoder.layers
        pre_ln = bool(self.model.config.do_layer_norm_before)
        for layer_idx, layer in enumerate(layers):
            if ("attn", layer_idx) in self.predictors:
                if pre_ln:
                    self.handles.append(layer.self_attn_layer_norm.register_forward_pre_hook(self._make_feature_hook("attn", layer_idx)))
                else:
                    self.handles.append(layer.register_forward_pre_hook(self._make_layer_feature_hook("attn", layer_idx)))
                self.handles.append(layer.self_attn.out_proj.register_forward_pre_hook(self._make_attn_oracle_hook(layer_idx, layer)))

            if ("mlp", layer_idx) in self.predictors:
                if pre_ln:
                    self.handles.append(layer.final_layer_norm.register_forward_pre_hook(self._make_feature_hook("mlp", layer_idx)))
                else:
                    self.handles.append(layer.fc1.register_forward_pre_hook(self._make_feature_hook("mlp", layer_idx)))
                self.handles.append(layer.fc1.register_forward_hook(self._make_mlp_oracle_hook(layer_idx, layer)))
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False

    def _predict_mask(self, kind: str, layer_idx: int, keep_frac: float) -> torch.Tensor:
        key = (kind, layer_idx)
        predictor = self.predictors[key]
        feature = self.features[key].to(next(predictor.parameters()).device).float()
        with torch.no_grad():
            logits = predictor(feature).detach().cpu()
        return topk_mask(logits, keep_frac)

    def _make_feature_hook(self, kind: str, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            self.features[(kind, layer_idx)] = _flatten_tokens(inputs[0]).detach().cpu()
            return None

        return hook

    def _make_layer_feature_hook(self, kind: str, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            self.features[(kind, layer_idx)] = _flatten_tokens(inputs[0]).detach().cpu()
            return None

        return hook

    def _make_mlp_oracle_hook(self, layer_idx: int, layer: nn.Module):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            importance = _flatten_tokens(layer.activation_fn(output.float()).abs()).cpu()
            oracle = topk_mask(importance, self.mlp_keep_frac)
            pred = self._predict_mask("mlp", layer_idx, self.mlp_keep_frac)
            self.oracle_masks[("mlp", layer_idx)] = oracle
            self.pred_masks[("mlp", layer_idx)] = pred
            self.stats[("mlp", layer_idx)].add(oracle, pred, importance)
            return output

        return hook

    def _make_attn_oracle_hook(self, layer_idx: int, layer: nn.Module):
        num_heads = int(layer.self_attn.num_heads)
        head_dim = int(layer.self_attn.head_dim)

        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            bsz, seq_len, _ = hidden.shape
            heads = hidden.view(bsz, seq_len, num_heads, head_dim)
            importance = _flatten_tokens(heads.float().norm(dim=-1)).cpu()
            oracle = topk_mask(importance, self.attn_keep_frac)
            pred = self._predict_mask("attn", layer_idx, self.attn_keep_frac)
            self.oracle_masks[("attn", layer_idx)] = oracle
            self.pred_masks[("attn", layer_idx)] = pred
            self.stats[("attn", layer_idx)].add(oracle, pred, importance)
            return None

        return hook


class PredictorMaskApplier:
    """Apply predictor masks during a sparse forward pass."""

    def __init__(self, model: nn.Module, predictors: dict[MaskKey, nn.Module], mlp_keep_frac: float, attn_keep_frac: float):
        self.model = model
        self.predictors = predictors
        self.mlp_keep_frac = mlp_keep_frac
        self.attn_keep_frac = attn_keep_frac
        self.handles: list[torch.utils.hooks.RemovableHandle] = []
        self.features: dict[MaskKey, torch.Tensor] = {}
        self.masks: dict[MaskKey, torch.Tensor] = {}

    def __enter__(self):
        layers = self.model.model.decoder.layers
        pre_ln = bool(self.model.config.do_layer_norm_before)
        for layer_idx, layer in enumerate(layers):
            if ("attn", layer_idx) in self.predictors:
                if pre_ln:
                    self.handles.append(layer.self_attn_layer_norm.register_forward_pre_hook(self._make_feature_hook("attn", layer_idx)))
                else:
                    self.handles.append(layer.register_forward_pre_hook(self._make_layer_feature_hook("attn", layer_idx)))
                self.handles.append(layer.self_attn.out_proj.register_forward_pre_hook(self._make_attn_apply_hook(layer_idx, layer)))

            if ("mlp", layer_idx) in self.predictors:
                if pre_ln:
                    self.handles.append(layer.final_layer_norm.register_forward_pre_hook(self._make_feature_hook("mlp", layer_idx)))
                else:
                    self.handles.append(layer.fc1.register_forward_pre_hook(self._make_feature_hook("mlp", layer_idx)))
                self.handles.append(layer.fc1.register_forward_hook(self._make_mlp_apply_hook(layer_idx)))
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False

    def _make_feature_hook(self, kind: str, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            self.features[(kind, layer_idx)] = _flatten_tokens(inputs[0]).detach().cpu()
            return None

        return hook

    def _make_layer_feature_hook(self, kind: str, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            self.features[(kind, layer_idx)] = _flatten_tokens(inputs[0]).detach().cpu()
            return None

        return hook

    def _mask_from_feature(self, kind: str, layer_idx: int, keep_frac: float, device: torch.device, dtype: torch.dtype):
        key = (kind, layer_idx)
        predictor = self.predictors[key]
        feature = self.features[key].to(next(predictor.parameters()).device).float()
        with torch.no_grad():
            logits = predictor(feature).detach().cpu()
        mask = topk_mask(logits, keep_frac)
        return mask.to(device=device, dtype=dtype)

    def _make_mlp_apply_hook(self, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            mask = self._mask_from_feature("mlp", layer_idx, self.mlp_keep_frac, output.device, output.dtype)
            return _apply_token_mask(output, mask, layer_idx, "Predictor")

        return hook

    def _make_attn_apply_hook(self, layer_idx: int, layer: nn.Module):
        num_heads = int(layer.self_attn.num_heads)
        head_dim = int(layer.self_attn.head_dim)

        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            bsz, seq_len, _ = hidden.shape
            mask = self._mask_from_feature("attn", layer_idx, self.attn_keep_frac, hidden.device, hidden.dtype)
            heads = hidden.view(bsz, seq_len, num_heads, head_dim)
            masked = (heads * mask.view(bsz, seq_len, num_heads).unsqueeze(-1)).reshape(bsz, seq_len, num_heads * head_dim)
            return (masked,) + inputs[1:]

        return hook


class StaticMaskApplier:
    """Apply precomputed oracle masks during a sparse forward pass."""

    def __init__(self, model: nn.Module, masks: dict[MaskKey, torch.Tensor]):
        self.model = model
        self.masks = masks
        self.handles: list[torch.utils.hooks.RemovableHandle] = []

    def __enter__(self):
        layers = self.model.model.decoder.layers
        for layer_idx, layer in enumerate(layers):
            if ("attn", layer_idx) in self.masks:
                self.handles.append(layer.self_attn.out_proj.register_forward_pre_hook(self._make_attn_apply_hook(layer_idx, layer)))
            if ("mlp", layer_idx) in self.masks:
                self.handles.append(layer.fc1.register_forward_hook(self._make_mlp_apply_hook(layer_idx)))
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False

    def _make_mlp_apply_hook(self, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            mask = self.masks[("mlp", layer_idx)].to(device=output.device, dtype=output.dtype)
            return _apply_token_mask(output, mask, layer_idx, "Static")

        return hook

    def _make_attn_apply_hook(self, layer_idx: int, layer: nn.Module):
        num_heads = int(layer.self_attn.num_heads)
        head_dim = int(layer.self_attn.head_dim)

        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            bsz, seq_len, _ = hidden.shape
            mask = self.masks[("attn", layer_idx)].to(device=hidden.device, dtype=hidden.dtype)
            heads = hidden.view(bsz, seq_len, num_heads, head_dim)
            masked = (heads * mask.view(bsz, seq_len, num_heads).unsqueeze(-1)).reshape(bsz, seq_len, num_heads * head_dim)
            return (masked,) + inputs[1:]

        return hook
