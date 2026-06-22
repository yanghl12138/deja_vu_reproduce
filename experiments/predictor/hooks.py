from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import torch
from torch import nn

from experiments.common.adapters import AttentionSpec, get_model_adapter
from experiments.common.hooks import HookHandleGroup
from experiments.common.targets import (
    AttentionQueryHeadTarget,
    MLPIntermediateTarget,
    apply_token_mask,
    flatten_tokens,
    replace_first_input,
)
from dataset import topk_mask


MaskKey = tuple[str, int]


def _flatten_tokens(x: torch.Tensor) -> torch.Tensor:
    return flatten_tokens(x)


def _apply_token_mask(output: torch.Tensor, mask: torch.Tensor, layer_idx: int, label: str) -> torch.Tensor:
    return apply_token_mask(output, mask, layer_idx, label)


def _replace_first_input(inputs: tuple[torch.Tensor, ...], hidden: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return replace_first_input(inputs, hidden)


def get_decoder_layers(model: nn.Module):
    return get_model_adapter(model).decoder_layers()


def is_opt_model(model: nn.Module) -> bool:
    return getattr(getattr(model, "config", None), "model_type", None) == "opt"


def model_num_layers(model: nn.Module) -> int:
    return get_model_adapter(model).num_layers()


def mlp_target_dim(config) -> int:
    dim = getattr(config, "ffn_dim", None)
    if dim is None:
        dim = getattr(config, "intermediate_size", None)
    if dim is None:
        raise RuntimeError(f"Could not infer MLP target dimension from {type(config).__name__}.")
    return int(dim)


def num_attention_heads(config) -> int:
    heads = getattr(config, "num_attention_heads", None)
    if heads is None:
        raise RuntimeError(f"Could not infer num_attention_heads from {type(config).__name__}.")
    return int(heads)


def _uses_opt_pre_layer_norm(model: nn.Module) -> bool:
    return bool(getattr(getattr(model, "config", None), "do_layer_norm_before", False))


def attention_shape(attn: nn.Module, config=None) -> tuple[int, int]:
    heads = getattr(attn, "num_heads", None)
    if heads is None:
        heads = getattr(attn, "num_attention_heads", None)
    if heads is None and config is not None:
        heads = getattr(config, "num_attention_heads", None)
    if heads is None:
        raise RuntimeError(f"Could not infer attention head count for {type(attn).__name__}.")

    head_dim = getattr(attn, "head_dim", None)
    if head_dim is None:
        hidden_size = getattr(attn, "hidden_size", None)
        if hidden_size is None and config is not None:
            hidden_size = getattr(config, "hidden_size", None)
        if hidden_size is None and config is not None:
            hidden_size = getattr(config, "word_embed_proj_dim", None)
        if hidden_size is None:
            raise RuntimeError(f"Could not infer attention head dimension for {type(attn).__name__}.")
        head_dim = int(hidden_size) // int(heads)
    return int(heads), int(head_dim)


def find_attention_output_projection(layer: nn.Module) -> tuple[nn.Module, nn.Module, str]:
    attn = getattr(layer, "self_attn", None)
    if attn is None:
        raise RuntimeError(f"Unsupported attention structure in {type(layer).__name__}: no self_attn.")
    if hasattr(attn, "out_proj"):
        return attn.out_proj, attn, "out_proj_input"
    if hasattr(attn, "o_proj"):
        return attn.o_proj, attn, "o_proj_input"
    raise RuntimeError(f"Unsupported attention output projection in {type(layer).__name__}.")


def find_mlp_down_projection(layer: nn.Module) -> tuple[nn.Module, str]:
    if hasattr(layer, "fc2"):
        return layer.fc2, "fc2_input"
    mlp = getattr(layer, "mlp", None)
    if mlp is not None and hasattr(mlp, "down_proj"):
        return mlp.down_proj, "down_proj_input"
    if hasattr(layer, "down_proj"):
        return layer.down_proj, "down_proj_input"
    raise RuntimeError(f"Unsupported MLP structure in {type(layer).__name__}.")


def _feature_registration(model: nn.Module, layer: nn.Module, kind: str) -> tuple[nn.Module, bool, str]:
    if kind == "attn":
        if hasattr(layer, "self_attn_layer_norm"):
            return layer.self_attn_layer_norm, True, "self_attn_layer_norm_input"
        if hasattr(layer, "input_layernorm"):
            return layer.input_layernorm, True, "input_layernorm_input"
        return layer, True, "layer_input"

    if kind == "mlp":
        if hasattr(layer, "final_layer_norm"):
            if _uses_opt_pre_layer_norm(model):
                return layer.final_layer_norm, True, "final_layer_norm_input"
            return layer.fc1, True, "fc1_input"
        if hasattr(layer, "post_attention_layernorm"):
            return layer.post_attention_layernorm, True, "post_attention_layernorm_input"
        if hasattr(layer, "fc1"):
            return layer.fc1, True, "fc1_input"
        return layer, True, "layer_input"

    raise ValueError(f"Unsupported feature source kind: {kind}")


def feature_source_description(model: nn.Module, layer: nn.Module, kind: str) -> str:
    return get_model_adapter(model).feature_source(layer, kind).source


class PredictorDataCollector:
    """Collect per-layer predictor features and oracle importance scores."""

    def __init__(self, model: nn.Module, collect_mlp: bool = True, collect_attn: bool = True):
        self.model = model
        self.adapter = get_model_adapter(model)
        self.collect_mlp = collect_mlp
        self.collect_attn = collect_attn
        self.handles = HookHandleGroup()
        self.mlp_features = defaultdict(list)
        self.mlp_importance = defaultdict(list)
        self.attn_features = defaultdict(list)
        self.attn_importance = defaultdict(list)
        self.feature_sources: dict[MaskKey, str] = {}
        self.importance_sources: dict[MaskKey, str] = {}

    def __enter__(self):
        layers = self.adapter.decoder_layers()
        opt_model = self.adapter.model_type == "opt"
        for layer_idx, layer in enumerate(layers):
            if self.collect_attn:
                feature_spec = self.adapter.feature_source(layer, "attn")
                self.feature_sources[("attn", layer_idx)] = feature_spec.source
                self._register_feature_handle(
                    feature_spec.module, feature_spec.hook_type == "pre", "attn", layer_idx
                )
                attn_spec = self.adapter.attention_output(layer)
                self.importance_sources[("attn", layer_idx)] = attn_spec.source
                self.handles.append(
                    attn_spec.projection.register_forward_pre_hook(
                        self._make_attn_importance_hook(layer_idx, attn_spec)
                    )
                )

            if self.collect_mlp:
                feature_spec = self.adapter.feature_source(layer, "mlp")
                self.feature_sources[("mlp", layer_idx)] = feature_spec.source
                self._register_feature_handle(
                    feature_spec.module, feature_spec.hook_type == "pre", "mlp", layer_idx
                )
                if opt_model:
                    self.importance_sources[("mlp", layer_idx)] = "activation_fc1_output"
                    self.handles.append(layer.fc1.register_forward_hook(self._make_opt_mlp_importance_hook(layer_idx, layer)))
                else:
                    mlp_target = self.adapter.mlp_importance_target(layer)
                    self.importance_sources[("mlp", layer_idx)] = mlp_target.source
                    self.handles.append(
                        mlp_target.module.register_forward_pre_hook(self._make_mlp_down_importance_hook(layer_idx))
                    )
        return self

    def __exit__(self, exc_type, exc, tb):
        self.handles.remove_all()
        return False

    def _register_feature_handle(self, module: nn.Module, pre_hook: bool, kind: str, layer_idx: int) -> None:
        if pre_hook:
            self.handles.append(module.register_forward_pre_hook(self._make_feature_pre_hook(kind, layer_idx)))
        else:
            self.handles.append(module.register_forward_hook(self._make_feature_hook(kind, layer_idx)))

    def _append_feature(self, kind: str, layer_idx: int, hidden: torch.Tensor) -> None:
        target = self.mlp_features if kind == "mlp" else self.attn_features
        target[layer_idx].append(_flatten_tokens(hidden).cpu().to(torch.float16))

    def _make_feature_pre_hook(self, kind: str, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            self._append_feature(kind, layer_idx, inputs[0])
            return None

        return hook

    def _make_feature_hook(self, kind: str, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            self._append_feature(kind, layer_idx, output)
            return output

        return hook

    def _make_opt_mlp_importance_hook(self, layer_idx: int, layer: nn.Module):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            with torch.no_grad():
                importance = MLPIntermediateTarget.opt_importance_from_fc1_output(layer, output)
                self.mlp_importance[layer_idx].append(_flatten_tokens(importance).cpu().to(torch.float16))
            return output

        return hook

    def _make_mlp_down_importance_hook(self, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            with torch.no_grad():
                importance = MLPIntermediateTarget.down_projection_importance(hidden)
                self.mlp_importance[layer_idx].append(_flatten_tokens(importance).cpu().to(torch.float16))
            return None

        return hook

    def _make_attn_importance_hook(self, layer_idx: int, attn_spec: AttentionSpec):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            importance = AttentionQueryHeadTarget.importance(
                hidden, attn_spec.num_heads, attn_spec.head_dim, layer_idx
            )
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


class _FeatureMixin:
    model: nn.Module
    predictors: dict[MaskKey, nn.Module]
    feature_sources: dict[MaskKey, MaskKey]
    handles: list[torch.utils.hooks.RemovableHandle]
    features: dict[MaskKey, torch.Tensor]

    def _register_feature_hook(self, layers, source_key: MaskKey) -> None:
        kind, layer_idx = source_key
        layer = layers[layer_idx]
        adapter = getattr(self, "adapter", get_model_adapter(self.model))
        feature_spec = adapter.feature_source(layer, kind)
        if feature_spec.hook_type == "pre":
            self.handles.append(
                feature_spec.module.register_forward_pre_hook(self._make_feature_pre_hook(kind, layer_idx))
            )
        else:
            self.handles.append(feature_spec.module.register_forward_hook(self._make_feature_hook(kind, layer_idx)))

    def _make_feature_pre_hook(self, kind: str, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            self.features[(kind, layer_idx)] = _flatten_tokens(inputs[0]).detach().cpu()
            return None

        return hook

    def _make_feature_hook(self, kind: str, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            self.features[(kind, layer_idx)] = _flatten_tokens(output).detach().cpu()
            return output

        return hook

    def _predict_mask(self, kind: str, layer_idx: int, keep_frac: float) -> torch.Tensor:
        key = (kind, layer_idx)
        feature_key = self.feature_sources.get(key, key)
        predictor = self.predictors[key]
        if feature_key not in self.features:
            raise RuntimeError(f"Missing predictor feature {feature_key} for target {key}")
        feature = self.features[feature_key].to(next(predictor.parameters()).device).float()
        with torch.no_grad():
            logits = predictor(feature).detach().cpu()
        return topk_mask(logits, keep_frac)


class OracleAndPredictorMaskRecorder(_FeatureMixin):
    """Record oracle masks, predictor masks, and classification metrics during a dense pass."""

    def __init__(
        self,
        model: nn.Module,
        predictors: dict[MaskKey, nn.Module],
        mlp_keep_frac: float,
        attn_keep_frac: float,
        feature_sources: dict[MaskKey, MaskKey] | None = None,
    ):
        self.model = model
        self.adapter = get_model_adapter(model)
        self.predictors = predictors
        self.mlp_keep_frac = mlp_keep_frac
        self.attn_keep_frac = attn_keep_frac
        self.feature_sources = feature_sources or {}
        self.handles = HookHandleGroup()
        self.features: dict[MaskKey, torch.Tensor] = {}
        self.oracle_masks: dict[MaskKey, torch.Tensor] = {}
        self.pred_masks: dict[MaskKey, torch.Tensor] = {}
        self.stats: dict[MaskKey, MaskStats] = defaultdict(MaskStats)

    def __enter__(self):
        layers = self.adapter.decoder_layers()
        registered_features: set[MaskKey] = set()
        for target_key in self.predictors:
            source_key = self.feature_sources.get(target_key, target_key)
            if source_key not in registered_features:
                self._register_feature_hook(layers, source_key)
                registered_features.add(source_key)

        opt_model = self.adapter.model_type == "opt"
        for layer_idx, layer in enumerate(layers):
            if ("attn", layer_idx) in self.predictors:
                attn_spec = self.adapter.attention_output(layer)
                self.handles.append(
                    attn_spec.projection.register_forward_pre_hook(
                        self._make_attn_oracle_hook(layer_idx, attn_spec)
                    )
                )

            if ("mlp", layer_idx) in self.predictors:
                if opt_model:
                    self.handles.append(layer.fc1.register_forward_hook(self._make_opt_mlp_oracle_hook(layer_idx, layer)))
                else:
                    mlp_target = self.adapter.mlp_importance_target(layer)
                    self.handles.append(
                        mlp_target.module.register_forward_pre_hook(self._make_mlp_down_oracle_hook(layer_idx))
                    )
        return self

    def __exit__(self, exc_type, exc, tb):
        self.handles.remove_all()
        return False

    def _record_mlp_masks(self, layer_idx: int, importance: torch.Tensor) -> None:
        oracle = topk_mask(importance, self.mlp_keep_frac)
        pred = self._predict_mask("mlp", layer_idx, self.mlp_keep_frac)
        self.oracle_masks[("mlp", layer_idx)] = oracle
        self.pred_masks[("mlp", layer_idx)] = pred
        self.stats[("mlp", layer_idx)].add(oracle, pred, importance)

    def _make_opt_mlp_oracle_hook(self, layer_idx: int, layer: nn.Module):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            importance = _flatten_tokens(MLPIntermediateTarget.opt_importance_from_fc1_output(layer, output)).cpu()
            self._record_mlp_masks(layer_idx, importance)
            return output

        return hook

    def _make_mlp_down_oracle_hook(self, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            importance = _flatten_tokens(MLPIntermediateTarget.down_projection_importance(inputs[0])).cpu()
            self._record_mlp_masks(layer_idx, importance)
            return None

        return hook

    def _make_attn_oracle_hook(self, layer_idx: int, attn_spec: AttentionSpec):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            importance = AttentionQueryHeadTarget.flat_importance(
                hidden, attn_spec.num_heads, attn_spec.head_dim, layer_idx
            ).cpu()
            oracle = topk_mask(importance, self.attn_keep_frac)
            pred = self._predict_mask("attn", layer_idx, self.attn_keep_frac)
            self.oracle_masks[("attn", layer_idx)] = oracle
            self.pred_masks[("attn", layer_idx)] = pred
            self.stats[("attn", layer_idx)].add(oracle, pred, importance)
            return None

        return hook


class PredictorMaskApplier(_FeatureMixin):
    """Apply predictor masks during a sparse forward pass."""

    def __init__(
        self,
        model: nn.Module,
        predictors: dict[MaskKey, nn.Module],
        mlp_keep_frac: float,
        attn_keep_frac: float,
        feature_sources: dict[MaskKey, MaskKey] | None = None,
    ):
        self.model = model
        self.adapter = get_model_adapter(model)
        self.predictors = predictors
        self.mlp_keep_frac = mlp_keep_frac
        self.attn_keep_frac = attn_keep_frac
        self.feature_sources = feature_sources or {}
        self.handles = HookHandleGroup()
        self.features: dict[MaskKey, torch.Tensor] = {}
        self.masks: dict[MaskKey, torch.Tensor] = {}

    def __enter__(self):
        layers = self.adapter.decoder_layers()
        registered_features: set[MaskKey] = set()
        for target_key in self.predictors:
            source_key = self.feature_sources.get(target_key, target_key)
            if source_key not in registered_features:
                self._register_feature_hook(layers, source_key)
                registered_features.add(source_key)

        opt_model = self.adapter.model_type == "opt"
        for layer_idx, layer in enumerate(layers):
            if ("attn", layer_idx) in self.predictors:
                attn_spec = self.adapter.attention_output(layer)
                self.handles.append(
                    attn_spec.projection.register_forward_pre_hook(self._make_attn_apply_hook(layer_idx, attn_spec))
                )

            if ("mlp", layer_idx) in self.predictors:
                if opt_model:
                    self.handles.append(layer.fc1.register_forward_hook(self._make_mlp_output_apply_hook(layer_idx)))
                else:
                    mlp_target = self.adapter.mlp_importance_target(layer)
                    self.handles.append(
                        mlp_target.module.register_forward_pre_hook(self._make_mlp_input_apply_hook(layer_idx))
                    )
        return self

    def __exit__(self, exc_type, exc, tb):
        self.handles.remove_all()
        return False

    def _mask_from_feature(self, kind: str, layer_idx: int, keep_frac: float, device: torch.device, dtype: torch.dtype):
        mask = self._predict_mask(kind, layer_idx, keep_frac)
        return mask.to(device=device, dtype=dtype)

    def _make_mlp_output_apply_hook(self, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            mask = self._mask_from_feature("mlp", layer_idx, self.mlp_keep_frac, output.device, output.dtype)
            return _apply_token_mask(output, mask, layer_idx, "Predictor")

        return hook

    def _make_mlp_input_apply_hook(self, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            mask = self._mask_from_feature("mlp", layer_idx, self.mlp_keep_frac, hidden.device, hidden.dtype)
            return _replace_first_input(inputs, _apply_token_mask(hidden, mask, layer_idx, "Predictor"))

        return hook

    def _make_attn_apply_hook(self, layer_idx: int, attn_spec: AttentionSpec):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            mask = self._mask_from_feature("attn", layer_idx, self.attn_keep_frac, hidden.device, hidden.dtype)
            masked = AttentionQueryHeadTarget.apply_mask(
                hidden, mask, attn_spec.num_heads, attn_spec.head_dim, layer_idx
            )
            return _replace_first_input(inputs, masked)

        return hook


class StaticMaskApplier:
    """Apply precomputed oracle masks during a sparse forward pass."""

    def __init__(self, model: nn.Module, masks: dict[MaskKey, torch.Tensor]):
        self.model = model
        self.adapter = get_model_adapter(model)
        self.masks = masks
        self.handles = HookHandleGroup()

    def __enter__(self):
        layers = self.adapter.decoder_layers()
        opt_model = self.adapter.model_type == "opt"
        for layer_idx, layer in enumerate(layers):
            if ("attn", layer_idx) in self.masks:
                attn_spec = self.adapter.attention_output(layer)
                self.handles.append(
                    attn_spec.projection.register_forward_pre_hook(self._make_attn_apply_hook(layer_idx, attn_spec))
                )
            if ("mlp", layer_idx) in self.masks:
                if opt_model:
                    self.handles.append(layer.fc1.register_forward_hook(self._make_mlp_output_apply_hook(layer_idx)))
                else:
                    mlp_target = self.adapter.mlp_importance_target(layer)
                    self.handles.append(
                        mlp_target.module.register_forward_pre_hook(self._make_mlp_input_apply_hook(layer_idx))
                    )
        return self

    def __exit__(self, exc_type, exc, tb):
        self.handles.remove_all()
        return False

    def _make_mlp_output_apply_hook(self, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            mask = self.masks[("mlp", layer_idx)].to(device=output.device, dtype=output.dtype)
            return _apply_token_mask(output, mask, layer_idx, "Static")

        return hook

    def _make_mlp_input_apply_hook(self, layer_idx: int):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            mask = self.masks[("mlp", layer_idx)].to(device=hidden.device, dtype=hidden.dtype)
            return _replace_first_input(inputs, _apply_token_mask(hidden, mask, layer_idx, "Static"))

        return hook

    def _make_attn_apply_hook(self, layer_idx: int, attn_spec: AttentionSpec):
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]):
            hidden = inputs[0]
            mask = self.masks[("attn", layer_idx)].to(device=hidden.device, dtype=hidden.dtype)
            masked = AttentionQueryHeadTarget.apply_mask(
                hidden, mask, attn_spec.num_heads, attn_spec.head_dim, layer_idx
            )
            return _replace_first_input(inputs, masked)

        return hook
