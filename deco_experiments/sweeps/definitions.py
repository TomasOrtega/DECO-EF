"""Sweep definitions and helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.config import expand_runs


def count_runs(config: dict[str, Any]) -> int:
    return len(expand_runs(config))


def split_run(config: dict[str, Any], run_index: int) -> dict[str, Any]:
    return expand_runs(config, run_index=run_index)[0].to_dict()


def config_paths(root: str | Path = "configs") -> list[Path]:
    return sorted(Path(root).glob("*.yaml"))
