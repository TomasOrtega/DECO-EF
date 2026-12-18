"""The post-hoc table must use one shared rate and its unchanged traces."""

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("run_real_data", SCRIPTS / "run_real_data.py")
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)
sys.path.remove(str(SCRIPTS))


@pytest.mark.parametrize("losses, expected_index", [([[0, 1], [10, 2]], 1), ([[0, 1], [2, 1]], 0)])
def test_one_mean_loss_choice_is_shared_by_seeds(tmp_path, monkeypatch, losses, expected_index):
    monkeypatch.setattr(RUNNER, "OUTPUT", tmp_path)
    environment = {"fingerprint": "fixture", "eta_grid": [0.1, 1.0],
                   "config": {"seed_count": 2, "methods": ["dogd"], "selection": "mean loss"}}
    for seed, values in enumerate(losses):
        runs, traces = [], {}
        for index, loss in enumerate(values):
            runs.append({"label": "dogd", "method": "dogd", "eta_index": index,
                         "eta0": environment["eta_grid"][index], "cumulative_network_loss": loss})
            for key in RUNNER.TRACE_FIELDS:
                traces[f"dogd_eta{index:02d}__{key}"] = np.array([seed * 10 + index])
        path = tmp_path / "sweep" / "toy" / f"s{seed:02d}"
        RUNNER.write_json(path.with_suffix(".json"), {"fingerprint": "fixture", "seed": seed, "runs": runs})
        np.savez_compressed(path.with_suffix(".npz"), **traces)
    (tmp_path / "real" / "toy").mkdir(parents=True)

    RUNNER.select_dataset("toy", environment)

    selection = json.loads((tmp_path / "real/toy/selection.json").read_text())
    assert selection["selected_index"]["dogd"] == expected_index
    for seed in range(2):
        path = tmp_path / "real" / "toy" / f"s{seed:02d}_dogd"
        summary = json.loads(path.with_suffix(".json").read_text())
        assert summary["eta0"] == environment["eta_grid"][expected_index]
        with np.load(path.with_suffix(".npz")) as trace:
            for key in RUNNER.TRACE_FIELDS:
                np.testing.assert_array_equal(trace[key], [seed * 10 + expected_index])


def test_row_scaling_preserves_targets_and_feature_dimension(monkeypatch):
    x = torch.tensor([[0.0], [2.0], [100.0]])
    y = torch.tensor([0.0, 1.0, 10.0])
    monkeypatch.setattr(RUNNER, "parse_libsvm", lambda path: (x, y))
    monkeypatch.setattr(RUNNER, "sha256", lambda path: "fixture")
    monkeypatch.setattr(RUNNER, "libsvm_dataset_metadata", lambda name: {"url": "fixture"})

    features, targets, metadata = RUNNER.normalize_dataset("toy")

    assert metadata["rows"] == 3
    assert features.shape == (3, 1)
    torch.testing.assert_close(features, torch.tensor([[0.0], [1.0], [1.0]], dtype=torch.float64))
    torch.testing.assert_close(targets, y.double())
    assert metadata["feature_standardization"] is False
    assert metadata["target_standardization"] is False
    assert metadata["intercept"] is False


@pytest.mark.parametrize("rows,rounds", [(20640, 1032), (8192, 409), (3107, 155), (4177, 208)])
def test_full_stream_keeps_every_complete_twenty_agent_round(rows, rounds):
    indices = RUNNER.evaluation_indices(rows, 20, 7)
    assert len(indices) == rounds * 20
    assert len(indices.unique()) == len(indices)
    expected = torch.randperm(rows, generator=torch.Generator().manual_seed(7))[:rounds * 20]
    torch.testing.assert_close(indices, expected)


def test_dogd_is_unprojected_and_metadata_is_method_specific():
    from deco_experiments.data import ClientStreams
    clients = ClientStreams([torch.ones(2, 1), torch.ones(2, 1)], [torch.full((2,), 100.0), torch.full((2,), 100.0)])
    config = {"methods": ["dogd", "dc_dogd"], "bits_per_coordinate": 5,
              "potential": "exponential", "epsilon": 1, "graph": "complete", "agents": 2,
              "gamma": 0.5, "baseline_radius": 0.01}
    dogd, _ = RUNNER.evaluate(clients, torch.zeros(1), "dogd", 0, config, eta=10.0)
    compressed, _ = RUNNER.evaluate(clients, torch.zeros(1), "dc_dogd", 0, config, eta=10.0)
    assert dogd["gamma"] is None and dogd["projection_radius"] is None
    assert dogd["projection_events"] == 0
    assert compressed["gamma"] == 0.5 and compressed["projection_radius"] == 0.01
    assert compressed["projection_events"] > 0
    assert dogd["cumulative_network_loss"] < compressed["cumulative_network_loss"]
