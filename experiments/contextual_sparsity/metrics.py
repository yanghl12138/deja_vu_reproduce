from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class MetricTotals:
    dense_loss_sum: float = 0.0
    sparse_loss_sum: float = 0.0
    kl_sum: float = 0.0
    mse_sum: float = 0.0
    top1_matches: float = 0.0
    token_count: float = 0.0

    @torch.no_grad()
    def add(self, dense_logits: torch.Tensor, sparse_logits: torch.Tensor, input_ids: torch.Tensor) -> None:
        dense_shift = dense_logits[:, :-1, :].float()
        sparse_shift = sparse_logits[:, :-1, :].float()
        labels = input_ids[:, 1:].reshape(-1)
        vocab = dense_shift.shape[-1]
        tokens = labels.numel()

        dense_flat = dense_shift.reshape(-1, vocab)
        sparse_flat = sparse_shift.reshape(-1, vocab)

        self.dense_loss_sum += F.cross_entropy(dense_flat, labels, reduction="sum").item()
        self.sparse_loss_sum += F.cross_entropy(sparse_flat, labels, reduction="sum").item()

        dense_log_probs = F.log_softmax(dense_flat, dim=-1)
        sparse_log_probs = F.log_softmax(sparse_flat, dim=-1)
        dense_probs = dense_log_probs.exp()
        self.kl_sum += F.kl_div(sparse_log_probs, dense_probs, reduction="sum").item()
        self.mse_sum += F.mse_loss(sparse_flat, dense_flat, reduction="sum").item() / vocab
        self.top1_matches += (sparse_flat.argmax(dim=-1) == dense_flat.argmax(dim=-1)).sum().item()
        self.token_count += float(tokens)

    def as_dict(self) -> dict[str, float]:
        if self.token_count == 0:
            raise RuntimeError("No tokens were added to MetricTotals.")

        dense_loss = self.dense_loss_sum / self.token_count
        sparse_loss = self.sparse_loss_sum / self.token_count
        return {
            "dense_loss": dense_loss,
            "sparse_loss": sparse_loss,
            "loss_delta": sparse_loss - dense_loss,
            "dense_ppl": _safe_exp(dense_loss),
            "sparse_ppl": _safe_exp(sparse_loss),
            "ppl_ratio": _safe_exp(sparse_loss - dense_loss),
            "kl_dense_to_sparse": self.kl_sum / self.token_count,
            "logit_mse": self.mse_sum / self.token_count,
            "top1_agreement": self.top1_matches / self.token_count,
            "num_tokens": self.token_count,
        }


def _safe_exp(value: float) -> float:
    if value > 80:
        return float("inf")
    return math.exp(value)

