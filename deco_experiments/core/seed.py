"""Deterministic seed handling."""

from __future__ import annotations

from dataclasses import dataclass
import os
import random
from typing import Any


@dataclass(frozen=True)
class SeedState:
    seed: int
    deterministic_torch: bool
    python_hash_seed: str | None
    cuda_available: bool


def set_global_seed(seed: int, *, deterministic_torch: bool = True) -> SeedState:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed % (2**32 - 1))
    except ModuleNotFoundError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except TypeError:  # pragma: no cover - older torch
                torch.use_deterministic_algorithms(True)
    except ModuleNotFoundError:
        return SeedState(seed, deterministic_torch, os.environ.get("PYTHONHASHSEED"), False)
    return SeedState(seed, deterministic_torch, os.environ.get("PYTHONHASHSEED"), torch.cuda.is_available())


def seed_everything(seed: int, *, deterministic_torch: bool = True) -> SeedState:
    return set_global_seed(seed, deterministic_torch=deterministic_torch)


def rng_snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = {"python_hash_seed": os.environ.get("PYTHONHASHSEED")}
    try:
        import torch

        snapshot["torch_initial_seed"] = torch.initial_seed()
        snapshot["cuda_device_count"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except ModuleNotFoundError:
        snapshot["torch_available"] = False
    return snapshot


@dataclass
class SeedStream:
    """Small deterministic seed stream for subcomponents."""

    root: int
    counter: int = 0

    def next(self, label: str = "") -> int:
        self.counter += 1
        value = (self.root * 1_000_003 + self.counter * 9_176 + sum(map(ord, label))) % (2**31 - 1)
        return int(value)
