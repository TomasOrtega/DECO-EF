"""The compression diagnostic pairs its seven runs on one shared stream."""

import copy
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location("compression_diagnostic", ROOT / "scripts/run_compression_diagnostic.py")
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)
sys.path.remove(str(ROOT / "scripts"))


def canonical_pair(graph, compressor):
    return json.dumps({"graph": graph, "compressor": compressor}, sort_keys=True)


def test_protocol_and_graphs_match_the_paper_settings():
    config = json.loads(RUNNER.CONFIG.read_text())
    assert config["seeds"] == list(range(100))
    assert (config["agents"], config["rounds"], config["dimension"]) == (20, 3000, 20)
    assert config["center_scale"] == 2.0 and config["noise_std"] == 0.03
    assert config["potential"] == "exponential"
    assert config["gamma"] == 0.5 and config["schedule"] == {"type": "constant", "q": 1}
    assert len(config["variants"]) == 7
    expected_pairs = [canonical_pair({"name": "complete"}, {"name": "uniform_quantization", "b": bits})
                      for bits in (3, 4, 5, 6)]
    expected_pairs += [
        canonical_pair({"name": "complete"}, {"name": "identity"}),
        canonical_pair({"name": "ring"}, {"name": "uniform_quantization", "b": 3}),
        canonical_pair({"name": "toroidal-grid", "rows": 4, "cols": 5}, {"name": "uniform_quantization", "b": 3}),
    ]
    configured_pairs = [canonical_pair(variant["graph"], variant["compressor"]) for variant in config["variants"]]
    assert sorted(configured_pairs) == sorted(expected_pairs)
    for variant in config["variants"]:
        graph = RUNNER.make_graph(**variant["graph"], n=20)
        expected_degree = {"complete": 20, "ring": 3, "toroidal-grid": 5}[variant["graph"]["name"]]
        torch.testing.assert_close(graph.weights.sum(0), torch.ones(20, dtype=torch.float64))
        assert (graph.weights > 0).sum(1).tolist() == [expected_degree] * 20


def test_seed_replay_pairing_and_known_comparator(tmp_path):
    config = json.loads(RUNNER.CONFIG.read_text())
    config.update(seeds=[0, 1], rounds=8, dimension=4)
    environment = {"fingerprint": "fixture", "config": config}
    for seed in config["seeds"]:
        RUNNER.run_seed(seed, environment, tmp_path, resume=False)
    report = RUNNER.build_report(environment, tmp_path)
    assert report["run_count"] == report["finite_run_count"] == 14
    for paired in report["paired_vs_exact"].values():
        differences = paired["regret_differences"]
        np.testing.assert_allclose(differences, paired["loss_differences"], atol=1e-13)
        assert paired["mean"] == np.mean(differences)
        assert paired["sample_sd"] == np.std(differences, ddof=1)

    clients, comparator = RUNNER.synthetic_problem(agents=20, rounds=8, dimension=4,
                                                   seed=0, center_scale=2, noise_std=0.03)
    expected = np.cumsum([np.mean([float((x[t] @ comparator - y[t]).abs())
                                   for x, y in zip(clients.xs, clients.ys)]) for t in range(8)])
    for variant in config["variants"]:
        stem = tmp_path / "runs" / f"s000_{variant['label']}"
        with np.load(stem.with_suffix(".npz")) as trace:
            np.testing.assert_allclose(trace["cumulative_comparator_loss"], expected, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(trace["network_regret"], trace["cumulative_network_loss"] - expected)
            np.testing.assert_array_equal(trace["cumulative_disagreement"], np.cumsum(trace["disagreement"]))
            assert trace["disagreement"][0] == 0
    reference_path = tmp_path / "runs/s000_complete_b3.npz"
    with np.load(reference_path) as archive:
        before = {key: archive[key].copy() for key in archive.files}
    RUNNER.run_seed(0, environment, tmp_path, resume=False)
    with np.load(reference_path) as archive:
        for key, values in before.items():
            np.testing.assert_array_equal(archive[key], values)

    changed = copy.deepcopy(environment)
    changed["fingerprint"] = "different"
    RUNNER.run_seed(0, changed, tmp_path, resume=True)
    assert json.loads(reference_path.with_suffix(".json").read_text())["fingerprint"] == "different"
