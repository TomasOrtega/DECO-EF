from pathlib import Path

from deco_experiments.io.plotting import plot_from_results
from deco_experiments.io.results import aggregate_summaries, validate_run_outputs
from deco_experiments.runners.online import run_smoke


def test_smoke_runner_writes_standard_outputs(tmp_path: Path) -> None:
    output = tmp_path / "run"
    result = run_smoke(output)
    assert result.summary["rounds"] == 8
    assert (output / "config.json").exists()
    assert (output / "metrics.jsonl").exists()
    assert (output / "summary.json").exists()
    assert (output / "metadata.json").exists()
    assert (output / "results.csv").exists()
    assert (output / "comparator.pt").exists()
    report = validate_run_outputs(output)
    assert report["ok"]


def test_aggregation_and_plot_fixture(tmp_path: Path) -> None:
    output = tmp_path / "run"
    run_smoke(output)
    csv_path = tmp_path / "summary.csv"
    rows = aggregate_summaries([tmp_path], csv_path)
    assert csv_path.exists()
    assert len(rows) == 1

    plot_dir = tmp_path / "plots"
    plot_from_results([tmp_path], plot_dir)
    assert (plot_dir / "aggregated_results.csv").exists()
