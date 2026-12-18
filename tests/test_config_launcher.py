from pathlib import Path

from deco_experiments.core.config import expand_runs, load_config
from deco_experiments.launch.launcher import discover_devices, job_array_index_from_env
from deco_experiments.launch.manifest import ManifestRecord, RunManifest


def test_config_expansion_and_manifest(tmp_path: Path, monkeypatch) -> None:
    config = {
        "experiment": "tiny",
        "output_root": str(tmp_path / "out"),
        "base": {
            "seeds": [0, 1],
            "dataset": {"name": "synthetic"},
            "algorithm": {"name": "dogd"},
            "graph": {"name": "ring"},
        },
        "sweep": {"algorithm.eta0": [0.1, 1.0]},
    }
    runs = expand_runs(config)
    assert len(runs) == 4
    assert runs[0].output_dir.parent.parent == tmp_path / "out"

    manifest = RunManifest(tmp_path / "manifest.jsonl")
    record = ManifestRecord.started("run", "out", seed=4).finish("complete")
    manifest.append(record)
    assert manifest.latest_status("run") == "complete"

    monkeypatch.setenv("DECO_RUN_INDEX", "3")
    assert job_array_index_from_env() == 3
    assert discover_devices()


def test_yaml_config_loads() -> None:
    data = load_config(Path(__file__).resolve().parents[1] / "configs/smoke.yaml")
    assert data["experiment"] == "smoke"
    assert len(expand_runs(data)) == 1
