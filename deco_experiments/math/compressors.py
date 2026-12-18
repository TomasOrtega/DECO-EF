"""Deterministic compressors and communication-bit accounting."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch


@dataclass(frozen=True)
class CompressionResult:
    values: torch.Tensor
    bits: int
    residual_norm: float
    metadata: dict[str, Any]


class Compressor:
    name = "base"

    def compress(self, vector: torch.Tensor) -> CompressionResult:
        raise NotImplementedError

    def bits(self, dimension: int) -> int:
        raise NotImplementedError


@dataclass(frozen=True)
class IdentityCompressor(Compressor):
    name: str = "identity"

    def compress(self, vector: torch.Tensor) -> CompressionResult:
        dense = vector.detach().clone()
        return CompressionResult(dense, self.bits(dense.numel()), 0.0, {"name": self.name})

    def bits(self, dimension: int) -> int:
        return int(32 * dimension)


@dataclass(frozen=True)
class TopKCompressor(Compressor):
    k: int | None = None
    fraction: float | None = None
    name: str = "topk"

    def _k(self, dimension: int) -> int:
        if self.k is not None:
            value = self.k
        elif self.fraction is not None:
            value = math.ceil(dimension * self.fraction)
        else:
            value = max(1, dimension // 10)
        return max(1, min(dimension, int(value)))

    def compress(self, vector: torch.Tensor) -> CompressionResult:
        flat = vector.detach().reshape(-1)
        k = self._k(flat.numel())
        if k >= flat.numel():
            dense = flat.clone()
        else:
            # Deterministic tie-breaking: larger magnitude first, lower flat
            # index first when magnitudes are equal.
            order = sorted(range(flat.numel()), key=lambda i: (-float(flat[i].abs().cpu()), i))
            idx = torch.as_tensor(order[:k], dtype=torch.long, device=flat.device)
            dense = torch.zeros_like(flat)
            dense[idx] = flat[idx]
        dense = dense.reshape_as(vector)
        residual = vector.detach() - dense
        return CompressionResult(dense, self.bits(flat.numel()), float(residual.norm().cpu()), {"name": self.name, "k": k})

    def bits(self, dimension: int) -> int:
        k = self._k(dimension)
        index_bits = max(1, math.ceil(math.log2(max(2, dimension))))
        return int(k * (32 + index_bits))


@dataclass(frozen=True)
class ScaledSignCompressor(Compressor):
    name: str = "scaled_sign"

    def compress(self, vector: torch.Tensor) -> CompressionResult:
        flat = vector.detach().reshape(-1)
        if flat.numel() == 0:
            dense = flat.clone()
            scale = 0.0
        else:
            scale_tensor = flat.abs().mean()
            dense = scale_tensor * torch.where(flat >= 0, torch.ones_like(flat), -torch.ones_like(flat))
            scale = float(scale_tensor.cpu())
        dense = dense.reshape_as(vector)
        residual = vector.detach() - dense
        return CompressionResult(
            dense,
            self.bits(flat.numel()),
            float(residual.norm().cpu()),
            {"name": self.name, "scale": scale},
        )

    def bits(self, dimension: int) -> int:
        return int(dimension + 32)


@dataclass(frozen=True)
class RandomKCompressor(TopKCompressor):
    """Uniform sampling without rescaling; mean-square residual is 1-k/d."""

    name: str = "randomk"

    def compress(self, vector: torch.Tensor) -> CompressionResult:
        flat = vector.detach().reshape(-1)
        indices = torch.randperm(flat.numel(), device=flat.device)[:self._k(flat.numel())]
        dense = torch.zeros_like(flat)
        dense[indices] = flat[indices]
        dense = dense.reshape_as(vector)
        return CompressionResult(dense, self.bits(flat.numel()), float((vector-dense).norm()), {"name": self.name})


@dataclass(frozen=True)
class UniformQuantizationCompressor(Compressor):
    levels: int = 8
    name: str = "uniform_quantization"

    def __post_init__(self) -> None:
        if self.levels <= 0:
            raise ValueError("levels must be positive")

    def compress(self, vector: torch.Tensor) -> CompressionResult:
        flat = vector.detach().reshape(-1)
        if flat.numel() == 0:
            dense = flat.clone()
            scale = 0.0
        else:
            max_abs = flat.abs().max()
            if float(max_abs.cpu()) == 0.0:
                dense = torch.zeros_like(flat)
            else:
                level = torch.floor(flat.abs() / max_abs * self.levels + 0.5)
                magnitudes = level.clamp(min=0, max=self.levels) / self.levels
                dense = torch.sign(flat) * magnitudes * max_abs
            scale = float(max_abs.cpu()) if flat.numel() else 0.0
        dense = dense.reshape_as(vector)
        residual = vector.detach() - dense
        return CompressionResult(
            dense,
            self.bits(flat.numel()),
            float(residual.norm().cpu()),
            {
                "name": self.name,
                "levels": self.levels,
                "bits_per_coordinate": uniform_quantization_bits_per_coordinate(self.levels),
                "scale": scale,
            },
        )

    def bits(self, dimension: int) -> int:
        return int(32 + dimension * uniform_quantization_bits_per_coordinate(self.levels))


@dataclass(frozen=True)
class LowRankCompressor(Compressor):
    rank: int = 1
    rows: int | None = None
    cols: int | None = None
    name: str = "low_rank"

    def __post_init__(self) -> None:
        if self.rank <= 0:
            raise ValueError("rank must be positive")
        if self.rows is not None and self.rows <= 0:
            raise ValueError("rows must be positive")
        if self.cols is not None and self.cols <= 0:
            raise ValueError("cols must be positive")

    def matrix_shape(self, dimension: int) -> tuple[int, int]:
        if dimension < 0:
            raise ValueError("dimension must be nonnegative")
        if dimension == 0:
            return (0, 0)
        if self.rows is not None and self.cols is not None:
            rows, cols = int(self.rows), int(self.cols)
            if rows * cols != dimension:
                raise ValueError(f"low-rank shape {rows}x{cols} does not match dimension {dimension}")
            return rows, cols
        if self.rows is not None:
            rows = int(self.rows)
            if dimension % rows != 0:
                raise ValueError(f"dimension {dimension} is not divisible by low-rank rows={rows}")
            return rows, dimension // rows
        if self.cols is not None:
            cols = int(self.cols)
            if dimension % cols != 0:
                raise ValueError(f"dimension {dimension} is not divisible by low-rank cols={cols}")
            return dimension // cols, cols
        return _balanced_matrix_shape(dimension)

    def effective_rank(self, dimension: int) -> int:
        rows, cols = self.matrix_shape(dimension)
        if rows == 0 or cols == 0:
            return 0
        return min(int(self.rank), rows, cols)

    def compress(self, vector: torch.Tensor) -> CompressionResult:
        flat = vector.detach().reshape(-1)
        rows, cols = self.matrix_shape(flat.numel())
        rank = self.effective_rank(flat.numel())
        if flat.numel() == 0:
            dense = flat.clone()
            singular_values: list[float] = []
        elif rank >= min(rows, cols):
            dense = flat.clone()
            singular_values = []
        else:
            matrix = flat.reshape(rows, cols)
            u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
            dense_matrix = (u[:, :rank] * s[:rank]).matmul(vh[:rank, :])
            dense = dense_matrix.reshape(-1)
            singular_values = [float(value) for value in s[:rank].detach().cpu()]
        dense = dense.reshape_as(vector)
        residual = vector.detach() - dense
        return CompressionResult(
            dense,
            self.bits(flat.numel()),
            float(residual.norm().cpu()),
            {
                "name": self.name,
                "rank": rank,
                "rows": rows,
                "cols": cols,
                "singular_values": singular_values,
            },
        )

    def bits(self, dimension: int) -> int:
        rows, cols = self.matrix_shape(dimension)
        rank = self.effective_rank(dimension)
        if dimension == 0:
            return 0
        if rank >= min(rows, cols):
            return int(32 * dimension)
        return int(32 * rank * (rows + cols + 1))


def make_compressor(config: dict[str, Any] | None = None) -> Compressor:
    config = dict(config or {})
    name = str(config.get("name", config.get("kind", "identity"))).lower().replace("-", "_")
    if name in {"identity", "none", "exact"}:
        return IdentityCompressor()
    if name in {"topk", "top_k"}:
        return TopKCompressor(k=config.get("k"), fraction=config.get("fraction"))
    if name in {"randomk", "random_k", "randk"}:
        return RandomKCompressor(k=config.get("k"), fraction=config.get("fraction"))
    if name in {"scaled_sign", "sign"}:
        return ScaledSignCompressor()
    if name in {"uniform", "uniform_quantization", "quantization", "scalar_quantization"}:
        bits = config.get("bits_per_coordinate", config.get("bits", config.get("b")))
        if bits is not None:
            levels = uniform_quantization_levels_for_bits(int(bits))
        else:
            levels = int(config.get("levels", config.get("s", 8)))
        return UniformQuantizationCompressor(levels=levels)
    if name in {"low_rank", "lowrank", "rank"}:
        rows = config.get("rows")
        cols = config.get("cols")
        shape = config.get("shape")
        if shape is not None:
            rows, cols = _parse_shape(shape)
        return LowRankCompressor(
            rank=int(config.get("rank", config.get("r", 1))),
            rows=None if rows is None else int(rows),
            cols=None if cols is None else int(cols),
        )
    raise ValueError(f"unknown compressor {name!r}")


UniformScalarQuantizationCompressor = UniformQuantizationCompressor


def bit_count(compressor: Compressor, dimension: int) -> int:
    return compressor.bits(dimension)


def uniform_quantization_levels_for_bits(bits_per_coordinate: int) -> int:
    """Return the finest magnitude grid that fits ``bits_per_coordinate``.

    One bit is used for the sign, so ``b`` bits per coordinate provide
    ``2^(b-1)`` magnitude codes on the normalized interval from zero to one.
    """

    if bits_per_coordinate < 2:
        raise ValueError("uniform quantization needs at least 2 bits per coordinate")
    return (1 << (bits_per_coordinate - 1)) - 1


def uniform_quantization_bits_per_coordinate(levels: int) -> int:
    if levels <= 0:
        raise ValueError("levels must be positive")
    return int(math.ceil(math.log2(levels + 1)) + 1)


def compressor_residual_alpha(compressor: Compressor, dimension: int) -> float:
    """Return the representative residual coefficient used by gamma^stoch."""

    if dimension <= 0:
        raise ValueError("dimension must be positive")
    if isinstance(compressor, IdentityCompressor):
        return 0.0
    if isinstance(compressor, TopKCompressor):
        k = compressor._k(dimension)
        return max(0.0, 1.0 - k / dimension)
    if isinstance(compressor, ScaledSignCompressor):
        return max(0.0, 1.0 - 1.0 / dimension)
    if isinstance(compressor, UniformQuantizationCompressor):
        return dimension / (4.0 * compressor.levels**2)
    if isinstance(compressor, LowRankCompressor):
        rows, cols = compressor.matrix_shape(dimension)
        if rows == 0 or cols == 0:
            return 0.0
        return max(0.0, 1.0 - compressor.effective_rank(dimension) / min(rows, cols))
    raise ValueError(f"unknown compressor type {type(compressor).__name__!r}")


def residual_norm(vector: torch.Tensor, compressor: Compressor) -> float:
    return compressor.compress(vector).residual_norm


def compress_matrix_rows(matrix: torch.Tensor, compressor: Compressor) -> tuple[torch.Tensor, int, float]:
    if isinstance(compressor, (IdentityCompressor, UniformQuantizationCompressor, ScaledSignCompressor, TopKCompressor)):
        if isinstance(compressor, IdentityCompressor):
            dense = matrix.clone()
        elif isinstance(compressor, UniformQuantizationCompressor):
            scale = matrix.abs().amax(dim=1, keepdim=True)
            level = torch.floor(matrix.abs() / scale.clamp_min(torch.finfo(matrix.dtype).tiny) * compressor.levels + 0.5)
            dense = matrix.sign() * level.clamp(max=compressor.levels) / compressor.levels * scale
        elif isinstance(compressor, ScaledSignCompressor):
            dense = torch.where(matrix >= 0, 1.0, -1.0) * matrix.abs().mean(dim=1, keepdim=True)
        else:
            scores = torch.rand_like(matrix) if isinstance(compressor, RandomKCompressor) else matrix.abs()
            indices = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :compressor._k(matrix.shape[1])]
            dense = torch.zeros_like(matrix).scatter(1, indices, matrix.gather(1, indices))
        return dense, matrix.shape[0] * compressor.bits(matrix.shape[1]), float((matrix - dense).norm(dim=1).sum())
    rows = []
    bits = 0
    residual = 0.0
    for row in matrix:
        result = compressor.compress(row)
        rows.append(result.values)
        bits += result.bits
        residual += result.residual_norm
    return torch.stack(rows, dim=0), bits, residual


def _balanced_matrix_shape(dimension: int) -> tuple[int, int]:
    rows = int(math.floor(math.sqrt(dimension)))
    while rows > 1 and dimension % rows != 0:
        rows -= 1
    return rows, dimension // rows


def _parse_shape(shape: Any) -> tuple[int, int]:
    if isinstance(shape, str):
        tokens = shape.lower().replace("x", ",").split(",")
        if len(tokens) != 2:
            raise ValueError("low-rank shape must have two dimensions")
        return int(tokens[0]), int(tokens[1])
    if isinstance(shape, (list, tuple)) and len(shape) == 2:
        return int(shape[0]), int(shape[1])
    raise ValueError("low-rank shape must be a string like '10x9' or a two-item list")
