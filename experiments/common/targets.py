from __future__ import annotations

from typing import Literal

import torch


AttentionGranularity = Literal["query_head", "kv_group"]
ATTENTION_GRANULARITIES: tuple[AttentionGranularity, ...] = ("query_head", "kv_group")


def flatten_tokens(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(-1, x.shape[-1]).detach()


def replace_first_input(inputs: tuple[torch.Tensor, ...], hidden: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return (hidden,) + inputs[1:]


def topk_mask_with_keep(scores: torch.Tensor, keep_frac: float) -> tuple[torch.Tensor, int]:
    dim = scores.shape[-1]
    if keep_frac >= 1.0:
        return torch.ones_like(scores, dtype=torch.bool), dim
    keep = max(1, min(dim, int(round(dim * keep_frac))))
    indices = scores.topk(keep, dim=-1).indices
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask.scatter_(-1, indices, True)
    return mask, keep


def topk_mask(scores: torch.Tensor, keep_frac: float) -> torch.Tensor:
    return topk_mask_with_keep(scores, keep_frac)[0]


def selected_unit_count(mask: torch.Tensor, keep: int) -> int:
    return int((mask.numel() // mask.shape[-1]) * keep)


def apply_token_mask(output: torch.Tensor, mask: torch.Tensor, layer_idx: int, label: str) -> torch.Tensor:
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


class MLPIntermediateTarget:
    kind = "mlp"

    @staticmethod
    def opt_importance_from_fc1_output(layer, output: torch.Tensor) -> torch.Tensor:
        return layer.activation_fn(output.float()).abs()

    @staticmethod
    def down_projection_importance(hidden: torch.Tensor) -> torch.Tensor:
        return hidden.float().abs()


class AttentionQueryHeadTarget:
    kind = "attn"
    granularity = "query_head"

    @staticmethod
    def reshape_heads(hidden: torch.Tensor, num_heads: int, head_dim: int, layer_idx: int) -> torch.Tensor:
        if hidden.shape[-1] != num_heads * head_dim:
            raise RuntimeError(
                f"Layer {layer_idx} attention output dim {hidden.shape[-1]} "
                f"does not match num_heads*head_dim={num_heads * head_dim}."
            )
        bsz, seq_len, _ = hidden.shape
        return hidden.view(bsz, seq_len, num_heads, head_dim)

    @classmethod
    def importance(cls, hidden: torch.Tensor, num_heads: int, head_dim: int, layer_idx: int) -> torch.Tensor:
        heads = cls.reshape_heads(hidden, num_heads, head_dim, layer_idx)
        return heads.float().norm(dim=-1)

    @classmethod
    def flat_importance(cls, hidden: torch.Tensor, num_heads: int, head_dim: int, layer_idx: int) -> torch.Tensor:
        return cls.importance(hidden, num_heads, head_dim, layer_idx).reshape(-1, num_heads)

    @classmethod
    def apply_mask(
        cls,
        hidden: torch.Tensor,
        mask: torch.Tensor,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden.shape
        heads = cls.reshape_heads(hidden, num_heads, head_dim, layer_idx)
        if mask.ndim == 2:
            mask = mask.view(bsz, seq_len, num_heads)
        if mask.shape != heads.shape[:-1]:
            raise RuntimeError(
                f"Attention mask mismatch at layer {layer_idx}: "
                f"mask={tuple(mask.shape)}, heads={tuple(heads.shape)}"
            )
        return (heads * mask.unsqueeze(-1)).reshape(bsz, seq_len, num_heads * head_dim)


class AttentionKVGroupTarget:
    kind = "attn"
    granularity = "kv_group"

    @staticmethod
    def _num_query_groups(num_heads: int, num_key_value_heads: int, layer_idx: int) -> int:
        if num_key_value_heads <= 0:
            raise RuntimeError(f"Layer {layer_idx} has invalid num_key_value_heads={num_key_value_heads}.")
        if num_heads % num_key_value_heads != 0:
            raise RuntimeError(
                f"Layer {layer_idx} num_attention_heads={num_heads} is not divisible by "
                f"num_key_value_heads={num_key_value_heads}."
            )
        return num_heads // num_key_value_heads

    @classmethod
    def reshape_groups(
        cls,
        hidden: torch.Tensor,
        num_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        layer_idx: int,
    ) -> torch.Tensor:
        query_groups = cls._num_query_groups(num_heads, num_key_value_heads, layer_idx)
        heads = AttentionQueryHeadTarget.reshape_heads(hidden, num_heads, head_dim, layer_idx)
        bsz, seq_len, _, _ = heads.shape
        return heads.view(bsz, seq_len, num_key_value_heads, query_groups, head_dim)

    @classmethod
    def importance(
        cls,
        hidden: torch.Tensor,
        num_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        layer_idx: int,
    ) -> torch.Tensor:
        groups = cls.reshape_groups(hidden, num_heads, num_key_value_heads, head_dim, layer_idx)
        return groups.float().norm(dim=-1).sum(dim=-1)

    @classmethod
    def flat_importance(
        cls,
        hidden: torch.Tensor,
        num_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        layer_idx: int,
    ) -> torch.Tensor:
        return cls.importance(hidden, num_heads, num_key_value_heads, head_dim, layer_idx).reshape(
            -1, num_key_value_heads
        )

    @classmethod
    def apply_mask(
        cls,
        hidden: torch.Tensor,
        mask: torch.Tensor,
        num_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        layer_idx: int,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden.shape
        query_groups = cls._num_query_groups(num_heads, num_key_value_heads, layer_idx)
        groups = cls.reshape_groups(hidden, num_heads, num_key_value_heads, head_dim, layer_idx)
        if mask.ndim == 2:
            mask = mask.view(bsz, seq_len, num_key_value_heads)
        if mask.shape != groups.shape[:-2]:
            raise RuntimeError(
                f"KV-group attention mask mismatch at layer {layer_idx}: "
                f"mask={tuple(mask.shape)}, groups={tuple(groups.shape)}"
            )
        masked = groups * mask.unsqueeze(-1).unsqueeze(-1)
        return masked.reshape(bsz, seq_len, num_key_value_heads * query_groups * head_dim)


def attention_target_for(granularity: AttentionGranularity):
    if granularity == "query_head":
        return AttentionQueryHeadTarget
    if granularity == "kv_group":
        return AttentionKVGroupTarget
    raise ValueError(f"Unsupported attention granularity: {granularity}")
