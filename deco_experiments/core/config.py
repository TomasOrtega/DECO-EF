"""Configuration loading and run expansion."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Iterable


Mapping = dict[str, Any]
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


@dataclass(frozen=True)
class RunSpec:
    """A fully-expanded independent run."""

    experiment: str
    run_id: str
    seed: int
    output_dir: Path
    dataset: Mapping = field(default_factory=dict)
    algorithm: Mapping = field(default_factory=dict)
    graph: Mapping = field(default_factory=dict)
    compressor: Mapping = field(default_factory=dict)
    schedule: Mapping = field(default_factory=dict)
    comparator: Mapping = field(default_factory=dict)
    metrics: Mapping = field(default_factory=dict)
    tags: tuple[str, ...] = ()
    raw: Mapping = field(default_factory=dict)
    run_index: int = 0

    def to_dict(self) -> Mapping:
        return {
            "experiment": self.experiment,
            "run_id": self.run_id,
            "run_index": self.run_index,
            "seed": self.seed,
            "output_dir": str(self.output_dir),
            "dataset": self.dataset,
            "algorithm": self.algorithm,
            "graph": self.graph,
            "compressor": self.compressor,
            "schedule": self.schedule,
            "comparator": self.comparator,
            "metrics": self.metrics,
            "tags": list(self.tags),
            "raw": self.raw,
        }


@dataclass(frozen=True)
class ExperimentConfig:
    """Loaded experiment config plus expanded independent runs."""

    name: str
    path: Path | None
    runs: tuple[RunSpec, ...]
    raw: Mapping

    def select(self, run_index: int | None) -> list[RunSpec]:
        if run_index is None:
            return list(self.runs)
        if run_index < 0 or run_index >= len(self.runs):
            raise IndexError(f"Run index {run_index} outside 0..{len(self.runs) - 1}.")
        return [self.runs[run_index]]


def load_config(path: str | Path, *, env: dict[str, str] | None = None) -> Mapping:
    """Load a JSON or YAML config file."""

    path = Path(path)
    text = path.read_text()
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        try:
            import yaml
        except ModuleNotFoundError as exc:  # pragma: no cover - exercised before uv sync --python 3.11
            raise RuntimeError("YAML configs require PyYAML; run `uv sync --python 3.11`.") from exc
        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} must contain a mapping at the top level.")
    return expand_env(data, env or os.environ)


def load_experiment_config(path: str | Path, *, run_index: int | None = None) -> ExperimentConfig:
    path = Path(path)
    raw = load_config(path)
    return ExperimentConfig(
        name=str(raw.get("experiment", "experiment")),
        path=path,
        runs=tuple(expand_runs(raw, run_index=run_index)),
        raw=raw,
    )


def stable_hash(data: Any, length: int = 12) -> str:
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:length]


def output_dir_for(root: str | Path, experiment: str, run_id: str) -> Path:
    return Path(root) / experiment / run_id


def expand_runs(config: Mapping, *, run_index: int | None = None) -> list[RunSpec]:
    """Expand a config into independent run specs.

    Supported shape:

    ``base`` supplies default sections, ``sweep`` maps dotted keys to lists, and
    ``runs`` optionally supplies explicit overrides.
    """

    if is_expanded_run(config):
        if run_index not in (None, 0, int(config.get("run_index", 0))):
            raise IndexError("Already-expanded run configs contain exactly one run.")
        raw = dict(config.get("raw", config))
        return [
            RunSpec(
                experiment=str(config.get("experiment", "experiment")),
                run_id=str(config["run_id"]),
                run_index=int(config.get("run_index", 0)),
                seed=int(config.get("seed", raw.get("seed", 0))),
                output_dir=Path(config["output_dir"]),
                dataset=dict(config.get("dataset", {})),
                algorithm=dict(config.get("algorithm", {})),
                graph=dict(config.get("graph", {})),
                compressor=dict(config.get("compressor", {})),
                schedule=dict(config.get("schedule", {})),
                comparator=dict(config.get("comparator", {})),
                metrics=dict(config.get("metrics", {})),
                tags=tuple(config.get("tags", ())),
                raw=raw,
            )
        ]

    experiment = str(config.get("experiment", "experiment"))
    output_root = Path(config.get("output_root", "outputs"))
    base = dict(config.get("base", {}))
    combos = []
    sweep = config.get("sweep", {})
    keys = list(sweep)
    values = [expand_sweep_values(sweep[key]) for key in keys]
    explicit_runs = config.get("runs")
    if not keys:
        combos = [] if explicit_runs is not None else [base]
    else:
        for value_tuple in product(*values):
            combo = copy.deepcopy(base)
            for key, value in zip(keys, value_tuple, strict=True):
                set_dotted(combo, key, value)
            combos.append(combo)
    if explicit_runs is not None:
        for item in explicit_runs:
            combo = deep_merge(base, item)
            if "seed" in item and "seeds" not in item:
                combo.pop("seeds", None)
            combos.append(combo)

    specs: list[RunSpec] = []
    for position, combo in enumerate(combos):
        seeds = combo.get("seeds", combo.get("seed", 0))
        if isinstance(seeds, int):
            seed_values = [seeds]
        else:
            seed_values = list(seeds)
        for seed in seed_values:
            run_payload = {k: v for k, v in combo.items() if k != "seeds"}
            run_payload["seed"] = int(seed)
            name_bits = {
                "i": position,
                "seed": int(seed),
                "dataset": section_name(run_payload.get("dataset")),
                "algorithm": section_name(run_payload.get("algorithm")),
                "graph": section_name(run_payload.get("graph")),
                "compressor": section_name(run_payload.get("compressor")),
                "schedule": run_payload.get("schedule", {}).get("kind"),
                "h": stable_hash(run_payload, 8),
            }
            run_id = str(combo.get("run_id") or format_run_id(name_bits))
            run_index_value = int(run_payload.get("run_index", len(specs)))
            output_dir = Path(run_payload.get("output_dir") or output_dir_for(output_root, experiment, run_id))
            specs.append(
                RunSpec(
                    experiment=experiment,
                    run_id=run_id,
                    run_index=run_index_value,
                    seed=int(seed),
                    output_dir=output_dir,
                    dataset=dict(run_payload.get("dataset", {})),
                    algorithm=dict(run_payload.get("algorithm", {})),
                    graph=dict(run_payload.get("graph", {})),
                    compressor=dict(run_payload.get("compressor", {})),
                    schedule=dict(run_payload.get("schedule", {})),
                    comparator=dict(run_payload.get("comparator", {})),
                    metrics=dict(run_payload.get("metrics", {})),
                    tags=tuple(run_payload.get("tags", ())),
                    raw=run_payload,
                )
            )
    if run_index is not None:
        if run_index < 0 or run_index >= len(specs):
            raise IndexError(f"Run index {run_index} outside 0..{len(specs) - 1}.")
        return [specs[run_index]]
    return specs


def expand_sweep_values(values: Any) -> list[Any]:
    """Expand a sweep axis, including compact numeric directives."""

    if isinstance(values, dict) and "logspace" in values:
        spec = values["logspace"]
        if not isinstance(spec, dict):
            raise ValueError("logspace sweep must be a mapping")
        start = float(spec.get("start", spec.get("min")))
        stop = float(spec.get("stop", spec.get("max")))
        count = int(spec.get("num", spec.get("count", spec.get("n", 0))))
        if start <= 0.0 or stop <= 0.0:
            raise ValueError("logspace sweep endpoints must be positive")
        if count <= 0:
            raise ValueError("logspace sweep count must be positive")
        if count == 1:
            return [start]
        log_start = math.log(start)
        log_stop = math.log(stop)
        step = (log_stop - log_start) / float(count - 1)
        expanded = [math.exp(log_start + step * index) for index in range(count)]
        expanded[0] = start
        expanded[-1] = stop
        return expanded
    if isinstance(values, str):
        raise ValueError("sweep axes must be lists or compact sweep directives")
    return list(values)


def is_expanded_run(config: Mapping) -> bool:
    return (
        "run_id" in config
        and "output_dir" in config
        and "base" not in config
        and "sweep" not in config
        and "runs" not in config
    )


def load_runs(path: str | Path, *, run_index: int | None = None) -> list[RunSpec]:
    return expand_runs(load_config(path), run_index=run_index)


def infer_run_index(value: int | None = None, env: dict[str, str] | None = None) -> int | None:
    if value is not None:
        return int(value)
    env_map = env or os.environ
    for key in (
        "DECO_RUN_INDEX",
        "SLURM_ARRAY_TASK_ID",
        "PBS_ARRAY_INDEX",
        "AWS_BATCH_JOB_ARRAY_INDEX",
        "LSB_JOBINDEX",
        "SGE_TASK_ID",
    ):
        raw = env_map.get(key)
        if raw not in (None, ""):
            index = int(raw)
            if key in {"LSB_JOBINDEX", "SGE_TASK_ID"}:
                index -= 1
            return index
    return None


def set_dotted(target: Mapping, key: str, value: Any) -> None:
    parts = key.split(".")
    cursor = target
    for part in parts[:-1]:
        next_cursor = cursor.get(part)
        if not isinstance(next_cursor, dict):
            next_cursor = {}
            cursor[part] = next_cursor
        cursor = next_cursor
    cursor[parts[-1]] = value


def deep_merge(base: Mapping, override: Mapping) -> Mapping:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def section_name(section: Any) -> str:
    if isinstance(section, dict):
        return str(section.get("name") or section.get("kind") or "none")
    return str(section or "none")


def format_run_id(bits: Mapping) -> str:
    parts = [
        f"{bits['i']:04d}",
        f"s{bits['seed']}",
        str(bits["dataset"]),
        str(bits["algorithm"]),
        str(bits["graph"]),
        str(bits["compressor"]),
    ]
    if bits.get("schedule"):
        parts.append(str(bits["schedule"]))
    parts.append(str(bits["h"]))
    clean = ["".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in part) for part in parts]
    return "_".join(clean)


def dump_config(path: str | Path, data: Mapping) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def write_run_config(path: str | Path, spec: RunSpec) -> None:
    payload = dict(spec.raw)
    payload["seed"] = spec.seed
    payload["run_id"] = spec.run_id
    payload["run_index"] = spec.run_index
    payload["output_dir"] = str(spec.output_dir)
    dump_config(
        path,
        {
            "experiment": spec.experiment,
            "output_root": str(spec.output_dir.parent.parent)
            if len(spec.output_dir.parents) > 1
            else str(spec.output_dir.parent),
            "base": payload,
        },
    )


def iter_run_indices(config_path: str | Path) -> Iterable[tuple[int, RunSpec]]:
    for index, spec in enumerate(load_runs(config_path)):
        yield index, spec


def expand_env(value: Any, env: dict[str, str]) -> Any:
    if isinstance(value, str):
        def replace(match: re.Match[str]) -> str:
            key, default = match.group(1), match.group(2)
            if key in env:
                return env[key]
            if default is not None:
                return default
            raise KeyError(f"Environment variable {key} is not set.")

        return _ENV_PATTERN.sub(replace, value)
    if isinstance(value, list):
        return [expand_env(item, env) for item in value]
    if isinstance(value, dict):
        return {key: expand_env(item, env) for key, item in value.items()}
    return value
