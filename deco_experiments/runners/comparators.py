"""Offline comparators for theorem-aligned DECO experiment streams."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch


@dataclass(frozen=True)
class ComparatorResult:
    weights: torch.Tensor
    losses: list[float]
    final_loss: float
    steps: int


def absolute_loss(
    weights: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    reduction: str = "mean",
) -> torch.Tensor:
    """Linear absolute prediction loss ``|<x, w> - y|``."""

    values = (x.matmul(weights) - y).abs()
    if reduction == "none":
        return values
    if reduction == "sum":
        return values.sum()
    if reduction == "mean":
        return values.mean()
    raise ValueError("reduction must be 'none', 'sum', or 'mean'")


def evaluate_network_absolute_loss(weights: torch.Tensor, rounds: Iterable[tuple[torch.Tensor, torch.Tensor]]) -> float:
    """Return cumulative network absolute loss for a fixed linear comparator."""

    total = torch.zeros((), dtype=weights.dtype, device=weights.device)
    with torch.no_grad():
        for x_round, y_round in rounds:
            x_round = x_round.to(device=weights.device, dtype=weights.dtype)
            y_round = y_round.to(device=weights.device, dtype=weights.dtype)
            total = total + absolute_loss(weights, x_round, y_round, reduction="sum")
    return float(total.cpu())


def fit_absolute_loss_comparator(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    l2_radius: float | None = None,
    lr: float = 0.05,
    steps: int = 500,
    batch_size: int | None = None,
    seed: int = 0,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    progress: bool = False,
) -> ComparatorResult:
    """Fit a fixed linear comparator for absolute regression loss in PyTorch.

    The objective is convex but nonsmooth; Adam with optional projection is a
    robust offline smoke-test solver for the small/medium experiment streams.
    """

    if x.ndim != 2:
        raise ValueError("x must be a matrix")
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same number of rows")
    if steps <= 0:
        raise ValueError("steps must be positive")

    device = torch.device(device) if device is not None else torch.device("cpu")
    x_train = x.to(device=device, dtype=dtype)
    y_train = y.to(device=device, dtype=dtype)
    weights = torch.zeros(x.shape[1], dtype=dtype, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([weights], lr=lr)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    losses: list[float] = []

    iterator = range(steps)
    if progress:
        try:
            from tqdm.auto import tqdm

            iterator = tqdm(iterator, desc="offline comparator")
        except Exception:
            pass

    for _ in iterator:
        optimizer.zero_grad(set_to_none=True)
        if batch_size is None or batch_size >= x_train.shape[0]:
            xb = x_train
            yb = y_train
        else:
            idx = torch.randint(x_train.shape[0], (batch_size,), generator=generator)
            xb = x_train[idx.to(device)]
            yb = y_train[idx.to(device)]
        loss = absolute_loss(weights, xb, yb, reduction="mean")
        loss.backward()
        optimizer.step()
        if l2_radius is not None:
            with torch.no_grad():
                norm = weights.norm()
                if norm > l2_radius:
                    weights.mul_(l2_radius / torch.clamp(norm, min=1.0e-12))
        losses.append(float(absolute_loss(weights.detach(), x_train, y_train).cpu()))

    final_weights = weights.detach().cpu()
    return ComparatorResult(
        weights=final_weights,
        losses=losses,
        final_loss=float(absolute_loss(final_weights, x.to(dtype=dtype), y.to(dtype=dtype)).cpu()),
        steps=steps,
    )

