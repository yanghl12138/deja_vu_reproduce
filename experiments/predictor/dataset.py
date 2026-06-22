from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset


def layer_dir(data_dir: str | Path, layer: int) -> Path:
    return Path(data_dir).expanduser().resolve() / f"layer_{layer}"


def load_layer_metadata(data_dir: str | Path, layer: int) -> dict:
    path = layer_dir(data_dir, layer)
    metadata_path = path / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata under {path}")
    return json.loads(metadata_path.read_text())


def load_layer_tensor(data_dir: str | Path, layer: int, kind: str, tensor_name: str) -> torch.Tensor:
    path = layer_dir(data_dir, layer)
    if kind not in {"mlp", "attn"}:
        raise ValueError(f"Unsupported kind: {kind}")
    if tensor_name not in {"features", "importance"}:
        raise ValueError(f"Unsupported tensor name: {tensor_name}")

    tensor_path = path / f"{kind}_{tensor_name}.pt"
    if tensor_path.exists():
        return torch.load(tensor_path, map_location="cpu").float()

    shard_path = path / "shards"
    shards = sorted(shard_path.glob(f"{kind}_{tensor_name}_*.pt"))
    if not shards:
        raise FileNotFoundError(f"Missing {kind} {tensor_name} tensors under {path}")
    return torch.cat([torch.load(p, map_location="cpu") for p in shards], dim=0).float()


def load_layer_tensors(data_dir: str | Path, layer: int, kind: str) -> tuple[torch.Tensor, torch.Tensor, dict]:
    if kind not in {"mlp", "attn"}:
        raise ValueError(f"Unsupported kind: {kind}")
    features = load_layer_tensor(data_dir, layer, kind, "features")
    importance = load_layer_tensor(data_dir, layer, kind, "importance")
    metadata = load_layer_metadata(data_dir, layer)
    return features, importance, metadata


def load_paired_tensors(
    data_dir: str | Path,
    *,
    feature_layer: int,
    feature_kind: str,
    target_layer: int,
    target_kind: str,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    features = load_layer_tensor(data_dir, feature_layer, feature_kind, "features")
    importance = load_layer_tensor(data_dir, target_layer, target_kind, "importance")
    feature_metadata = load_layer_metadata(data_dir, feature_layer)
    target_metadata = load_layer_metadata(data_dir, target_layer)
    if features.shape[0] != importance.shape[0]:
        raise ValueError(
            "Mismatched token counts for paired predictor tensors: "
            f"{feature_kind}@{feature_layer} features={tuple(features.shape)}, "
            f"{target_kind}@{target_layer} importance={tuple(importance.shape)}"
        )
    metadata = {
        **target_metadata,
        "feature_kind": feature_kind,
        "feature_layer": feature_layer,
        "target_kind": target_kind,
        "target_layer": target_layer,
        "feature_metadata": feature_metadata,
        "target_metadata": target_metadata,
    }
    return features, importance, metadata


def labels_from_importance(
    kind: str,
    importance: torch.Tensor,
    keep_frac: float,
    mlp_label_strategy: str = "nonzero",
) -> torch.Tensor:
    if kind == "mlp":
        if mlp_label_strategy == "nonzero":
            return (importance > 0).float()
        if mlp_label_strategy == "topk":
            return topk_mask(importance, keep_frac).float()
        raise ValueError(f"Unsupported MLP label strategy: {mlp_label_strategy}")
    if kind == "attn":
        return topk_mask(importance, keep_frac).float()
    raise ValueError(f"Unsupported kind: {kind}")


def topk_mask(scores: torch.Tensor, keep_frac: float) -> torch.Tensor:
    dim = scores.shape[-1]
    if keep_frac >= 1.0:
        return torch.ones_like(scores, dtype=torch.bool)
    keep = max(1, min(dim, int(round(dim * keep_frac))))
    indices = scores.topk(keep, dim=-1).indices
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask.scatter_(-1, indices, True)
    return mask


class PredictorLayerDataset(Dataset):
    def __init__(self, features: torch.Tensor, importance: torch.Tensor, labels: torch.Tensor):
        if features.shape[0] != labels.shape[0] or importance.shape[0] != labels.shape[0]:
            raise ValueError(
                f"Mismatched token counts: features={features.shape}, importance={importance.shape}, labels={labels.shape}"
            )
        self.features = features
        self.importance = importance
        self.labels = labels

    def __len__(self) -> int:
        return self.features.shape[0]

    def __getitem__(self, idx: int):
        return self.features[idx], self.labels[idx], self.importance[idx]
