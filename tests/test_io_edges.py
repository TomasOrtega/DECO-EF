import json
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from deco_experiments.io.plotting import plot_from_results
from deco_experiments.io.results import (
    ResultWriter,
    aggregate_summaries,
    flatten_mapping,
    package_versions,
    read_summaries,
    validate_run_outputs,
)


@dataclass(frozen=True)
class TinyPayload:
    value: int


def _summary() -> dict[str, object]:
    return {
        "method": "local",
        "rounds": 1,
        "cumulative_network_loss": 1.0,
        "final_disagreement": 0.0,
        "transmitted_bits": 0,
        "gossip_substeps": 0,
        "tensor_value": torch.tensor(2.0),
        "dataclass_value": TinyPayload(3),
    }


def test_result_writer_outputs_validate_and_flatten(tmp_path: Path) -> None:
    writer = ResultWriter(tmp_path)
    writer.write_config({"run": "tiny"})
    writer.append_metrics({"round": 1, "cumulative_network_loss": torch.tensor(1.0)})
    writer.write_summary(_summary())
    writer.write_metadata({"custom": "value"})

    report = validate_run_outputs(tmp_path)
    assert report["ok"]
    assert report["metrics_lines"] == 1
    assert json.loads((tmp_path / "metadata.json").read_text())["custom"] == "value"

    flat = flatten_mapping({"a": {"b": 1}, "c": 2})
    assert flat == {"a.b": 1, "c": 2}
    csv_text = (tmp_path / "results.csv").read_text()
    assert "dataclass_value.value" in csv_text


def test_validate_reports_missing_files_and_summary_fields(tmp_path: Path) -> None:
    tmp_path.joinpath("summary.json").write_text(json.dumps({"status": "complete", "rounds": 1}), encoding="utf-8")
    report = validate_run_outputs(tmp_path)
    assert not report["ok"]
    assert "config.json" in report["missing_files"]
    assert "method" in report["missing_summary_fields"]


def test_read_aggregate_empty_and_direct_summary_paths(tmp_path: Path) -> None:
    empty_csv = tmp_path / "empty.csv"
    assert aggregate_summaries([], empty_csv) == []
    assert empty_csv.read_text() == ""

    run_dir = tmp_path / "run"
    writer = ResultWriter(run_dir)
    writer.write_config({})
    writer.append_metrics({"round": 1})
    writer.write_summary(_summary())
    writer.write_metadata()
    direct = read_summaries([run_dir / "summary.json"])
    recursive = read_summaries([tmp_path])
    assert direct[0]["output_dir"] == str(run_dir)
    assert recursive[0]["method"] == "local"

    aggregate_csv = tmp_path / "aggregate.csv"
    rows = aggregate_summaries([tmp_path], aggregate_csv)
    assert len(rows) == 1
    assert "cumulative_network_loss" in aggregate_csv.read_text()


def test_plotting_outputs_artifact_or_fixture_and_rejects_unknown_kind(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    writer = ResultWriter(run_dir)
    writer.write_config({})
    writer.append_metrics({"round": 1})
    writer.write_summary(_summary())
    writer.write_metadata()

    plot_dir = tmp_path / "plots"
    plot_from_results([tmp_path], plot_dir, kind="loss_bits")
    assert (plot_dir / "aggregated_results.csv").exists()
    assert (plot_dir / "loss_bits.pdf").exists() or (plot_dir / "loss_bits_points.csv").exists()

    plot_from_results([tmp_path], plot_dir, kind="disagreement")
    assert (plot_dir / "disagreement.pdf").exists() or (plot_dir / "disagreement_points.csv").exists()

    with pytest.raises(ValueError, match="kind"):
        plot_from_results([tmp_path], plot_dir, kind="unknown")


def test_package_versions_returns_missing_packages_as_none() -> None:
    versions = package_versions(["definitely-not-a-real-package-for-deco-tests"])
    assert versions["definitely-not-a-real-package-for-deco-tests"] is None
