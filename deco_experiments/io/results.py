"""Run output files, metadata, and aggregation."""

from __future__ import annotations

import csv
from dataclasses import asdict, is_dataclass
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from typing import Any, Iterable


REQUIRED_RUN_FILES = ("config.json", "metrics.jsonl", "summary.json", "metadata.json", "results.csv")
REQUIRED_SUMMARY_FIELDS = (
    "method",
    "rounds",
    "cumulative_network_loss",
    "final_disagreement",
    "transmitted_bits",
    "gossip_substeps",
)


class ResultWriter:
    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self.metrics_path.write_text("")
        self.started = perf_counter()

    def write_config(self, config: dict[str, Any]) -> None:
        self._write_json("config.json", config)

    def append_metrics(self, metrics: dict[str, Any]) -> None:
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(_jsonable(metrics), sort_keys=True) + "\n")

    def write_summary(self, summary: dict[str, Any]) -> None:
        summary = {"status": "complete", **summary}
        self._write_json("summary.json", summary)
        self.write_results_csv(summary)
        self.write_results_parquet(summary)

    def write_metadata(self, metadata: dict[str, Any] | None = None) -> None:
        payload = default_metadata()
        payload.update(metadata or {})
        payload["wall_clock_seconds_at_write"] = perf_counter() - self.started
        self._write_json("metadata.json", payload)

    def write_results_csv(self, summary: dict[str, Any]) -> None:
        path = self.output_dir / "results.csv"
        flat = flatten_mapping(_jsonable(summary))
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(flat))
            writer.writeheader()
            writer.writerow(flat)

    def write_results_parquet(self, summary: dict[str, Any]) -> Path | None:
        """Write a single-row parquet mirror when pandas/pyarrow are installed."""

        try:
            import pandas as pd
            import pyarrow  # noqa: F401
        except ModuleNotFoundError:
            return None
        path = self.output_dir / "results.parquet"
        pd.DataFrame([flatten_mapping(_jsonable(summary))]).to_parquet(path, index=False)
        return path

    def _write_json(self, name: str, data: dict[str, Any]) -> None:
        (self.output_dir / name).write_text(json.dumps(_jsonable(data), indent=2, sort_keys=True) + "\n")


def default_metadata() -> dict[str, Any]:
    return {
        "git_commit": git_commit(),
        "command_line": sys.argv,
        "python": sys.version,
        "platform": platform.platform(),
        "packages": package_versions(["torch", "numpy", "pandas", "matplotlib", "pyyaml", "tqdm"]),
    }


def package_versions(names: Iterable[str]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def git_commit() -> str | None:
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def aggregate_summaries(paths: Iterable[str | Path], output: str | Path) -> list[dict[str, Any]]:
    rows = [flatten_mapping(row) for row in read_summaries(paths)]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        output.write_text("")
        return []
    if output.suffix == ".parquet":
        try:
            import pandas as pd
            import pyarrow  # noqa: F401
        except ModuleNotFoundError as exc:
            raise RuntimeError("Parquet aggregation requires `uv sync --python 3.11 --extra analysis`.") from exc
        pd.DataFrame(rows).to_parquet(output, index=False)
        return rows
    fieldnames = sorted({key for row in rows for key in row})
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def read_summaries(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            candidates = list(path.rglob("summary.json"))
        else:
            candidates = [path]
        for candidate in candidates:
            if candidate.name == "summary.json" and candidate.exists():
                data = json.loads(candidate.read_text())
                data.setdefault("output_dir", str(candidate.parent))
                summaries.append(data)
    return summaries


def validate_run_outputs(output_dir: str | Path) -> dict[str, Any]:
    """Validate the standard files and minimal summary schema for one run."""

    output_dir = Path(output_dir)
    missing = [name for name in REQUIRED_RUN_FILES if not (output_dir / name).exists()]
    summary_path = output_dir / "summary.json"
    summary: dict[str, Any] = {}
    missing_summary_fields: list[str] = []
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        missing_summary_fields = [field for field in REQUIRED_SUMMARY_FIELDS if field not in summary]
    metrics_lines = 0
    metrics_path = output_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_lines = sum(1 for line in metrics_path.read_text().splitlines() if line.strip())
    ok = not missing and not missing_summary_fields and metrics_lines >= int(summary.get("rounds", 0))
    return {
        "ok": ok,
        "output_dir": str(output_dir),
        "missing_files": missing,
        "missing_summary_fields": missing_summary_fields,
        "metrics_lines": metrics_lines,
    }


def flatten_mapping(data: dict[str, Any], *, prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in data.items():
        joined = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(flatten_mapping(value, prefix=joined))
        else:
            flat[joined] = value
    return flat


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    try:
        import torch

        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                return float(value.detach().cpu())
            return value.detach().cpu().tolist()
    except ModuleNotFoundError:
        pass
    return value
