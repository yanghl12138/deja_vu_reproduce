from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset


def layer_dir(data_dir: str | Path, layer: int) -> Path:
    return Path(data_dir).expanduser().resolve() / f"layer_{layer}"


def load_layer_tensors(data_dir: str | Path, layer: int, kind: str) -> tuple[torch.Tensor, torch.Tensor, dict]:
    path = layer_dir(data_dir, layer)
    if kind not in {"mlp", "attn"}:
        raise ValueError(f"Unsupported kind: {kind}")
    features_path = path / f"{kind}_features.pt"
    importance_path = path / f"{kind}_importance.pt"
    metadata_path = path / "metadata.json"
    if not features_path.exists() or not importance_path.exists():
        raise FileNotFoundError(f"Missing {kind} tensors under {path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata under {path}")

    features = torch.load(features_path, map_location="cpu").float()
    importance = torch.load(importance_path, map_location="cpu").float()
    metadata = json.loads(metadata_path.read_text())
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
