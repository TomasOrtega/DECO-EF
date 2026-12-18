"""Graph and gossip-matrix utilities."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class GraphSpec:
    name: str
    weights: torch.Tensor
    metadata: dict[str, float | int | str]

    @property
    def n(self) -> int:
        return int(self.weights.shape[0])

    @property
    def spectral_gap(self) -> float:
        return spectral_gap(self.weights)

    @property
    def mean_zero_contraction_factor(self) -> float:
        return mean_zero_contraction_factor(self.weights)


def uniform_closed_neighborhood_weights(
    neighborhoods: list[set[int] | list[int] | tuple[int, ...]],
    *,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Build row-uniform closed-neighborhood weights from node neighborhoods."""

    n = len(neighborhoods)
    if n <= 0:
        raise ValueError("at least one neighborhood is required")
    weights = torch.zeros((n, n), dtype=dtype)
    for i, raw_neighbors in enumerate(neighborhoods):
        neighbors = sorted(set(raw_neighbors))
        if i not in neighbors:
            raise ValueError(f"neighborhood {i} must include its own node")
        for j in neighbors:
            if j < 0 or j >= n:
                raise ValueError(f"node index {j} is outside [0, {n})")
        weights[i, neighbors] = 1.0 / len(neighbors)
    return weights


def ring_weights(n: int, *, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    if n < 2:
        raise ValueError("ring graph requires n >= 2")
    neighborhoods = [{i, (i - 1) % n, (i + 1) % n} for i in range(n)]
    return uniform_closed_neighborhood_weights(neighborhoods, dtype=dtype)


def complete_weights(n: int, *, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    if n <= 0:
        raise ValueError("complete graph requires n > 0")
    return torch.full((n, n), 1.0 / n, dtype=dtype)


def toroidal_grid_weights(
    rows: int,
    cols: int,
    *,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    if rows <= 0 or cols <= 0:
        raise ValueError("grid dimensions must be positive")

    def idx(r: int, c: int) -> int:
        return (r % rows) * cols + (c % cols)

    neighborhoods = []
    for r in range(rows):
        for c in range(cols):
            neighborhoods.append(
                {
                    idx(r, c),
                    idx(r - 1, c),
                    idx(r + 1, c),
                    idx(r, c - 1),
                    idx(r, c + 1),
                }
            )
    return uniform_closed_neighborhood_weights(neighborhoods, dtype=dtype)


ring_weight_matrix = ring_weights
complete_weight_matrix = complete_weights
toroidal_grid_weight_matrix = toroidal_grid_weights


def factor_grid(n: int) -> tuple[int, int]:
    if n <= 0:
        raise ValueError("n must be positive")
    root = int(math.sqrt(n))
    for rows in range(root, 0, -1):
        if n % rows == 0:
            return rows, n // rows
    return 1, n


def make_graph(
    name: str,
    n: int,
    *,
    rows: int | None = None,
    cols: int | None = None,
    dtype: torch.dtype = torch.float64,
) -> GraphSpec:
    normalized = name.lower().replace("_", "-")
    if normalized == "ring":
        weights = ring_weights(n, dtype=dtype)
        metadata = {"closed_degree": int((weights[0] > 0).sum()), "n": n}
    elif normalized in {"complete", "clique"}:
        weights = complete_weights(n, dtype=dtype)
        metadata = {"closed_degree": n, "n": n}
    elif normalized in {"torus", "toroidal-grid", "grid"}:
        if rows is None or cols is None:
            rows, cols = factor_grid(n)
        if rows * cols != n:
            raise ValueError(f"rows*cols must equal n; got {rows}*{cols} != {n}")
        weights = toroidal_grid_weights(rows, cols, dtype=dtype)
        metadata = {"closed_degree": int((weights[0] > 0).sum()), "n": n, "rows": rows, "cols": cols}
    else:
        raise ValueError("graph name must be ring, torus/toroidal-grid, or complete")
    rho = mean_zero_contraction_factor(weights)
    metadata["mean_zero_contraction_factor"] = rho
    metadata["spectral_gap"] = max(0.0, 1.0 - rho)
    return GraphSpec(normalized, weights, metadata)


def is_symmetric(weights: torch.Tensor, *, atol: float = 1.0e-10) -> bool:
    return bool(torch.allclose(weights, weights.T, atol=atol, rtol=0.0))


def is_doubly_stochastic(weights: torch.Tensor, *, atol: float = 1.0e-10) -> bool:
    one = torch.ones(weights.shape[0], dtype=weights.dtype, device=weights.device)
    return bool(
        torch.allclose(weights.sum(dim=0), one, atol=atol, rtol=0.0)
        and torch.allclose(weights.sum(dim=1), one, atol=atol, rtol=0.0)
    )


def spectral_gap(weights: torch.Tensor) -> float:
    """Return ``mu = 1 - rho``, the spectral gap of a symmetric gossip matrix."""

    rho = mean_zero_contraction_factor(weights)
    return max(0.0, 1.0 - rho)


def mean_zero_contraction_factor(weights: torch.Tensor) -> float:
    """Return ``rho``, the mean-zero contraction factor of a symmetric gossip matrix."""

    if weights.ndim != 2 or weights.shape[0] != weights.shape[1]:
        raise ValueError("weights must be a square matrix")
    eigvals = torch.linalg.eigvalsh(weights.to(dtype=torch.float64))
    if eigvals.numel() <= 1:
        return 0.0
    sorted_abs = torch.sort(eigvals.abs()).values
    return float(sorted_abs[-2].clamp(min=0.0, max=1.0))


def assert_gossip_matrix(weights: torch.Tensor) -> None:
    if not is_symmetric(weights):
        raise AssertionError("gossip matrix is not symmetric")
    if not is_doubly_stochastic(weights):
        raise AssertionError("gossip matrix is not doubly stochastic")
