"""Experiment metric helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class RoundMetrics:
    round: int
    cumulative_network_loss: float
    cumulative_comparator_loss: float | None
    network_regret: float | None
    disagreement: float
    transmitted_bits: int
    gossip_substeps: int
    elapsed_seconds: float
    eta_seconds_remaining: float | None = None
    clipped_queries: int = 0
    query_correction_sum: float = 0.0
    query_correction_max: float = 0.0

    def to_dict(self) -> dict[str, float | int | None]:
        data = asdict(self)
        for key in ("cumulative_comparator_loss", "network_regret"):
            if data[key] is None:
                data.pop(key)
        return data


def network_disagreement(states: torch.Tensor) -> float:
    if states.numel() == 0:
        return 0.0
    centered = states - states.mean(dim=0, keepdim=True)
    return float(centered.pow(2).sum(dim=1).mean().detach().cpu())


def absolute_round_loss(states: torch.Tensor, x_round: torch.Tensor, y_round: torch.Tensor) -> torch.Tensor:
    return (states.mul(x_round).sum(dim=1) - y_round).abs()


def network_round_loss(states: torch.Tensor, x_round: torch.Tensor, y_round: torch.Tensor) -> torch.Tensor:
    """Return ``N^{-1} sum_n bar_ell_t(x_n)`` for the current round."""

    pairwise_predictions = states.matmul(x_round.T)
    return (pairwise_predictions - y_round.unsqueeze(0)).abs().mean()


def absolute_round_gradients(states: torch.Tensor, x_round: torch.Tensor, y_round: torch.Tensor) -> torch.Tensor:
    residual = states.mul(x_round).sum(dim=1) - y_round
    return torch.sign(residual).unsqueeze(1) * x_round


def comparator_round_loss(weights: torch.Tensor, x_round: torch.Tensor, y_round: torch.Tensor) -> torch.Tensor:
    return (x_round.matmul(weights) - y_round).abs()


def estimate_eta_seconds(elapsed: float, completed: int, total: int) -> float | None:
    if completed <= 0 or total <= 0:
        return None
    remaining = max(0, total - completed)
    return elapsed / completed * remaining
