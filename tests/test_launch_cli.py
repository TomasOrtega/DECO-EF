import json
from pathlib import Path

from deco_experiments.cli import main
from deco_experiments.core.config import RunSpec, dump_config
from deco_experiments.launch.launcher import Launcher, launch_runs, run_indices_for_config, should_skip
from deco_experiments.launch.manifest import ManifestRecord, RunManifest, is_completed


def _run_spec(tmp_path: Path, run_id: str = "run") -> RunSpec:
    return RunSpec(
        experiment="launch",
        run_id=run_id,
        run_index=0,
        seed=3,
        output_dir=tmp_path / "out" / "launch" / run_id,
        dataset={"name": "synthetic"},
        algorithm={"name": "dogd"},
        graph={"name": "ring"},
        raw={"seed": 3},
    )


def test_manifest_tracks_latest_status_and_completion(tmp_path: Path) -> None:
    manifest = RunManifest(tmp_path / "manifest.jsonl")
    manifest.append(ManifestRecord.started("r1", "out", seed=1).finish("failed", "boom"))
    manifest.append(ManifestRecord.started("r1", "out", seed=1).finish("complete"))
    manifest.append(ManifestRecord.started("r2", "out2", seed=2))

    assert manifest.latest_status("r1") == "complete"
    assert manifest.latest_by_run_id()["r2"].status == "running"
    assert manifest.latest_status("missing") is None

    complete = tmp_path / "complete"
    complete.mkdir()
    (complete / "summary.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
    assert is_completed(complete)
    (complete / "summary.json").write_text("{bad json", encoding="utf-8")
    assert not is_completed(complete)
    assert not is_completed(tmp_path / "missing")


def test_launcher_dry_run_writes_run_config_metadata_and_manifest(tmp_path: Path) -> None:
    run = _run_spec(tmp_path)
    launcher = Launcher(manifest_path=tmp_path / "manifest.jsonl", dry_run=True, force_cpu=True)
    results = launcher.launch([run], resume=False, max_workers=1)

    assert len(results) == 1
    assert results[0].status == "planned"
    assert (run.output_dir / "config.json").exists()
    metadata = json.loads((run.output_dir / "metadata.json").read_text())
    assert metadata["status"] == "planned"
    assert metadata["device"] == "cpu"
    assert launcher.manifest.latest_status(run.run_id) == "planned"


def test_launcher_skips_completed_runs_when_resuming(tmp_path: Path) -> None:
    run = _run_spec(tmp_path)
    run.output_dir.mkdir(parents=True)
    (run.output_dir / "summary.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
    assert should_skip(run, resume=True)

    launcher = Launcher(manifest_path=tmp_path / "manifest.jsonl", dry_run=True, force_cpu=True)
    results = launcher.launch([run], resume=True, max_workers=1)
    assert results[0].status == "skipped"
    assert launcher.manifest.records() == []


def test_launch_runs_and_cli_expand_launch_validate_paths(tmp_path: Path, capsys) -> None:
    config_path = tmp_path / "launch.json"
    dump_config(
        config_path,
        {
            "experiment": "launch_cli",
            "output_root": str(tmp_path / "outputs"),
            "base": {
                "seed": 0,
                "dataset": {"name": "synthetic"},
                "algorithm": {"name": "dogd"},
                "graph": {"name": "ring"},
            },
            "sweep": {"algorithm.eta0": [0.1, 0.2]},
        },
    )

    assert list(run_indices_for_config(config_path)) == [0, 1]
    assert main(["expand", "--config", str(config_path), "--run-index", "1"]) == 0
    expanded = json.loads(capsys.readouterr().out)
    assert len(expanded) == 1
    assert expanded[0]["algorithm"]["eta0"] == 0.2

    manifest_path = tmp_path / "manifest.jsonl"
    assert main(["launch", "--config", str(config_path), "--dry-run", "--force-cpu", "--manifest", str(manifest_path)]) == 0
    assert RunManifest(manifest_path).latest_by_run_id()

    assert launch_runs(config_path, dry_run=True, force_cpu=True, manifest_path=tmp_path / "manifest2.jsonl") == 0


def test_cli_validate_reports_failed_outputs(tmp_path: Path, capsys) -> None:
    output_dir = tmp_path / "incomplete"
    output_dir.mkdir()
    (output_dir / "summary.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")

    assert main(["validate", str(output_dir)]) == 1
    reports = json.loads(capsys.readouterr().out)
    assert reports[0]["missing_files"]
