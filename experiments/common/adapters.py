from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from torch import nn


HookType = Literal["pre", "forward"]


@dataclass(frozen=True)
class ModuleHookSpec:
    module: nn.Module
    hook_type: HookType
    source: str


@dataclass(frozen=True)
class AttentionSpec:
    projection: nn.Module
    attention: nn.Module
    source: str
    num_heads: int
    num_key_value_heads: int
    num_key_value_groups: int
    head_dim: int


class BaseModelAdapter:
    adapter_name = "base"

    def __init__(self, model: nn.Module):
        self.model = model
        self.config = getattr(model, "config", None)
        if self.config is None:
            raise RuntimeError(f"Unsupported model {type(model).__name__}: missing .config.")

    @property
    def model_type(self) -> str | None:
        return getattr(self.config, "model_type", None)

    def decoder_layers(self):
        core = getattr(self.model, "model", None)
        if core is None:
            raise RuntimeError(f"Unsupported model structure: {type(self.model).__name__} has no .model module.")
        if hasattr(core, "decoder") and hasattr(core.decoder, "layers"):
            return core.decoder.layers
        if hasattr(core, "layers"):
            return core.layers
        raise RuntimeError(
            f"Unsupported model structure: {type(self.model).__name__}. "
            "Expected .model.decoder.layers or .model.layers."
        )

    def num_layers(self) -> int:
        return len(self.decoder_layers())

    def hidden_size(self) -> int:
        hidden = getattr(self.config, "hidden_size", None)
        if hidden is None:
            hidden = getattr(self.config, "word_embed_proj_dim", None)
        if hidden is None:
            raise RuntimeError(f"Could not infer hidden size from {type(self.config).__name__}.")
        return int(hidden)

    def mlp_target_dim(self) -> int:
        dim = getattr(self.config, "ffn_dim", None)
        if dim is None:
            dim = getattr(self.config, "intermediate_size", None)
        if dim is None:
            raise RuntimeError(f"Could not infer MLP target dimension from {type(self.config).__name__}.")
        return int(dim)

    def num_attention_heads(self) -> int:
        heads = getattr(self.config, "num_attention_heads", None)
        if heads is None:
            raise RuntimeError(f"Could not infer num_attention_heads from {type(self.config).__name__}.")
        return int(heads)

    def num_key_value_heads(self) -> int:
        heads = getattr(self.config, "num_key_value_heads", None)
        if heads is None:
            heads = self.num_attention_heads()
        return int(heads)

    def num_key_value_groups(self) -> int:
        kv_heads = self.num_key_value_heads()
        if kv_heads <= 0:
            raise RuntimeError(f"Invalid num_key_value_heads={kv_heads}.")
        return self.num_attention_heads() // kv_heads

    def attention_shape(self, attn: nn.Module | None = None) -> tuple[int, int]:
        heads = getattr(attn, "num_heads", None) if attn is not None else None
        if heads is None and attn is not None:
            heads = getattr(attn, "num_attention_heads", None)
        if heads is None:
            heads = self.num_attention_heads()

        head_dim = getattr(attn, "head_dim", None) if attn is not None else None
        if head_dim is None:
            head_dim = self.hidden_size() // int(heads)
        return int(heads), int(head_dim)

    def attention_output(self, layer: nn.Module) -> AttentionSpec:
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            raise RuntimeError(f"Unsupported attention structure in layer {type(layer).__name__}: no self_attn.")
        if hasattr(attn, "out_proj"):
            proj = attn.out_proj
            source = "out_proj_input"
        elif hasattr(attn, "o_proj"):
            proj = attn.o_proj
            source = "o_proj_input"
        else:
            raise RuntimeError(f"Unsupported attention projection in layer {type(layer).__name__}.")

        num_heads, head_dim = self.attention_shape(attn)
        return AttentionSpec(
            projection=proj,
            attention=attn,
            source=source,
            num_heads=num_heads,
            num_key_value_heads=self.num_key_value_heads(),
            num_key_value_groups=self.num_key_value_groups(),
            head_dim=head_dim,
        )

    def mlp_importance_target(self, layer: nn.Module) -> ModuleHookSpec:
        if hasattr(layer, "fc2"):
            return ModuleHookSpec(layer.fc2, "pre", "fc2_input")
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "down_proj"):
            return ModuleHookSpec(mlp.down_proj, "pre", "down_proj_input")
        if hasattr(layer, "down_proj"):
            return ModuleHookSpec(layer.down_proj, "pre", "down_proj_input")
        raise RuntimeError(f"Unsupported MLP structure in layer {type(layer).__name__}.")

    def mlp_feature_source(self, layer: nn.Module) -> ModuleHookSpec:
        if hasattr(layer, "post_attention_layernorm"):
            return ModuleHookSpec(layer.post_attention_layernorm, "pre", "post_attention_layernorm_input")
        if hasattr(layer, "fc1"):
            return ModuleHookSpec(layer.fc1, "pre", "fc1_input")
        return ModuleHookSpec(layer, "pre", "layer_input")

    def attention_feature_source(self, layer: nn.Module) -> ModuleHookSpec:
        if hasattr(layer, "self_attn_layer_norm"):
            return ModuleHookSpec(layer.self_attn_layer_norm, "pre", "self_attn_layer_norm_input")
        if hasattr(layer, "input_layernorm"):
            return ModuleHookSpec(layer.input_layernorm, "pre", "input_layernorm_input")
        return ModuleHookSpec(layer, "pre", "layer_input")

    def feature_source(self, layer: nn.Module, kind: str) -> ModuleHookSpec:
        if kind == "mlp":
            return self.mlp_feature_source(layer)
        if kind == "attn":
            return self.attention_feature_source(layer)
        raise ValueError(f"Unsupported feature source kind: {kind}")

    def summary(self) -> dict[str, int | str | None]:
        return {
            "adapter_name": self.adapter_name,
            "model_type": self.model_type,
            "num_attention_heads": self.num_attention_heads(),
            "num_key_value_heads": self.num_key_value_heads(),
            "num_key_value_groups": self.num_key_value_groups(),
            "mlp_target_dim": self.mlp_target_dim(),
        }


class OPTAdapter(BaseModelAdapter):
    adapter_name = "opt"

    def mlp_feature_source(self, layer: nn.Module) -> ModuleHookSpec:
        if hasattr(layer, "final_layer_norm") and bool(getattr(self.config, "do_layer_norm_before", False)):
            return ModuleHookSpec(layer.final_layer_norm, "pre", "final_layer_norm_input")
        if hasattr(layer, "fc1"):
            return ModuleHookSpec(layer.fc1, "pre", "fc1_input")
        return super().mlp_feature_source(layer)


class LlamaLikeAdapter(BaseModelAdapter):
    adapter_name = "llama_like"


def get_model_adapter(model: nn.Module) -> BaseModelAdapter:
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    if model_type == "opt":
        return OPTAdapter(model)

    adapter = LlamaLikeAdapter(model)
    # Fail early with a useful message if the model is not actually LLaMA-like.
    layers = adapter.decoder_layers()
    if len(layers) == 0:
        raise RuntimeError(f"Unsupported model {type(model).__name__}: no decoder layers found.")
    first = layers[0]
    adapter.attention_output(first)
    adapter.mlp_importance_target(first)
    return adapter


def get_decoder_layers(model: nn.Module):
    return get_model_adapter(model).decoder_layers()


def model_num_layers(model: nn.Module) -> int:
    return get_model_adapter(model).num_layers()

