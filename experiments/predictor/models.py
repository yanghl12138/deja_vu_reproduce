from __future__ import annotations

import torch
from torch import nn


class LowRankPredictor(nn.Module):
    """DejaVu-style factorized linear predictor."""

    def __init__(self, input_dim: int, output_dim: int, rank: int = 1000):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.rank = rank
        self.net = nn.Sequential(
            nn.Linear(input_dim, rank, bias=False),
            nn.Linear(rank, output_dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_predictor(input_dim: int, output_dim: int, rank: int) -> LowRankPredictor:
    return LowRankPredictor(input_dim=input_dim, output_dim=output_dim, rank=rank)


def load_predictor_checkpoint(path: str, map_location: str | torch.device = "cpu") -> tuple[LowRankPredictor, dict]:
    checkpoint = torch.load(path, map_location=map_location)
    model = build_predictor(
        input_dim=int(checkpoint["input_dim"]),
        output_dim=int(checkpoint["output_dim"]),
        rank=int(checkpoint["rank"]),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint

