import json
import random
from pathlib import Path

import pytest
import torch

from deco_experiments.core.config import (
    ExperimentConfig,
    deep_merge,
    dump_config,
    expand_env,
    expand_runs,
    expand_sweep_values,
    format_run_id,
    infer_run_index,
    iter_run_indices,
    load_config,
    load_experiment_config,
    load_runs,
    output_dir_for,
    section_name,
    set_dotted,
    stable_hash,
    write_run_config,
)
from deco_experiments.core.seed import SeedStream, rng_snapshot, seed_everything, set_global_seed


def test_env_expansion_supports_defaults_and_missing_errors(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
experiment: ${EXPERIMENT:-fallback}
output_root: ${ROOT}/outputs
base:
  dataset:
    path: ${DATASET:-synthetic}
""",
        encoding="utf-8",
    )

    loaded = load_config(config_path, env={"ROOT": str(tmp_path), "EXPERIMENT": "env_exp"})
    assert loaded["experiment"] == "env_exp"
    assert loaded["output_root"] == f"{tmp_path}/outputs"
    assert loaded["base"]["dataset"]["path"] == "synthetic"

    assert expand_env(["${A}", {"b": "${B:-bee}"}], {"A": "aye"}) == ["aye", {"b": "bee"}]
    with pytest.raises(KeyError):
        expand_env("${MISSING}", {})


def test_expand_runs_handles_sweeps_explicit_runs_selection_and_roundtrip(tmp_path: Path) -> None:
    config = {
        "experiment": "config_core",
        "output_root": str(tmp_path / "out"),
        "base": {
            "seeds": [1, 2],
            "dataset": {"name": "synthetic"},
            "algorithm": {"name": "dogd", "eta0": 0.1},
            "graph": {"name": "ring"},
            "compressor": {"name": "identity"},
        },
        "sweep": {"algorithm.eta0": [0.1, 0.2]},
        "runs": [{"run_id": "manual", "seed": 9, "algorithm": {"name": "local"}}],
    }
    runs = expand_runs(config)
    assert len(runs) == 5
    assert runs[0].run_index == 0
    assert runs[0].output_dir == output_dir_for(tmp_path / "out", "config_core", runs[0].run_id)
    assert runs[-1].run_id == "manual"
    assert runs[-1].algorithm["name"] == "local"

    selected = expand_runs(config, run_index=2)
    assert [run.run_id for run in selected] == [runs[2].run_id]
    with pytest.raises(IndexError):
        expand_runs(config, run_index=99)

    run_config = tmp_path / "expanded.json"
    write_run_config(run_config, runs[-1])
    roundtripped = load_runs(run_config)
    assert len(roundtripped) == 1
    assert roundtripped[0].run_id == "manual"
    assert roundtripped[0].output_dir == runs[-1].output_dir

    indexed = list(iter_run_indices(run_config))
    assert indexed[0][0] == 0
    assert indexed[0][1].run_id == "manual"


def test_logspace_sweep_directive_expands_to_numeric_grid(tmp_path: Path) -> None:
    values = expand_sweep_values({"logspace": {"start": 1.0e-2, "stop": 1.0e8, "num": 5}})
    assert values == pytest.approx([1.0e-2, 10.0 ** 0.5, 1.0e3, 10.0 ** 5.5, 1.0e8])

    config = {
        "experiment": "logspace",
        "output_root": str(tmp_path / "out"),
        "base": {"seed": 0, "algorithm": {"name": "dogd"}},
        "sweep": {"algorithm.eta0": {"logspace": {"start": 1.0e-2, "stop": 1.0e8, "num": 500}}},
    }
    runs = expand_runs(config)
    assert len(runs) == 500
    assert runs[0].algorithm["eta0"] == pytest.approx(1.0e-2)
    assert runs[-1].algorithm["eta0"] == pytest.approx(1.0e8)


def test_expanded_run_shape_and_experiment_config_selection(tmp_path: Path) -> None:
    expanded = {
        "experiment": "expanded",
        "run_id": "only",
        "run_index": 7,
        "seed": 11,
        "output_dir": str(tmp_path / "only"),
        "dataset": {"name": "synthetic"},
        "raw": {"seed": 11, "max_rounds": 1},
    }
    runs = expand_runs(expanded, run_index=7)
    assert len(runs) == 1
    assert runs[0].run_index == 7
    with pytest.raises(IndexError):
        expand_runs(expanded, run_index=1)

    config_path = tmp_path / "experiment.json"
    dump_config(config_path, {"experiment": "select", "base": {"seed": 0}})
    loaded = load_experiment_config(config_path)
    assert isinstance(loaded, ExperimentConfig)
    assert loaded.select(None)[0].experiment == "select"
    assert loaded.select(0)[0].run_index == 0
    with pytest.raises(IndexError):
        loaded.select(1)


def test_config_helper_functions_are_deterministic() -> None:
    target: dict[str, object] = {}
    set_dotted(target, "algorithm.schedule.q", 3)
    assert target == {"algorithm": {"schedule": {"q": 3}}}
    assert deep_merge({"a": {"x": 1}, "b": 2}, {"a": {"y": 3}}) == {"a": {"x": 1, "y": 3}, "b": 2}
    assert stable_hash({"b": 2, "a": 1}) == stable_hash({"a": 1, "b": 2})
    assert section_name({"kind": "ring"}) == "ring"
    assert section_name(None) == "none"
    assert (
        format_run_id(
            {
                "i": 2,
                "seed": 4,
                "dataset": "a/b",
                "algorithm": "dogd",
                "graph": "ring",
                "compressor": "top k",
                "h": "abc",
            }
        )
        == "0002_s4_a-b_dogd_ring_top-k_abc"
    )


def test_infer_run_index_supports_common_scheduler_environment_variables() -> None:
    assert infer_run_index(5, env={}) == 5
    assert infer_run_index(env={"DECO_RUN_INDEX": "6"}) == 6
    assert infer_run_index(env={"LSB_JOBINDEX": "6"}) == 5
    assert infer_run_index(env={"SGE_TASK_ID": "3"}) == 2
    assert infer_run_index(env={}) is None


def test_seed_helpers_are_reproducible() -> None:
    state = set_global_seed(123)
    first_python = random.random()
    first_torch = torch.rand(3)
    set_global_seed(123)
    assert random.random() == first_python
    assert torch.allclose(torch.rand(3), first_torch)
    assert state.seed == 123

    assert seed_everything(321).python_hash_seed == "321"
    stream_a = SeedStream(7)
    stream_b = SeedStream(7)
    assert [stream_a.next("part") for _ in range(3)] == [stream_b.next("part") for _ in range(3)]
    assert rng_snapshot()["python_hash_seed"] == "321"


def test_dump_config_writes_sorted_json(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "config.json"
    dump_config(path, {"z": 1, "a": {"b": 2}})
    payload = json.loads(path.read_text())
    assert payload == {"a": {"b": 2}, "z": 1}
