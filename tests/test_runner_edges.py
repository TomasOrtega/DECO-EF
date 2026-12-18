import json
from pathlib import Path

import pytest
import torch

from deco_experiments.core.config import RunSpec
from deco_experiments.data import ClientStreams, partition_clients, synthetic_regression_stream
from deco_experiments.io.results import validate_run_outputs
from deco_experiments.math.compressors import IdentityCompressor, TopKCompressor, UniformQuantizationCompressor
from deco_experiments.math.graphs import make_graph
from deco_experiments.math.potentials import Potential
from deco_experiments.runners.comparators import (
    absolute_loss,
    evaluate_network_absolute_loss,
    fit_absolute_loss_comparator,
)
from deco_experiments.runners.metrics import (
    RoundMetrics,
    absolute_round_gradients,
    absolute_round_loss,
    comparator_round_loss,
    estimate_eta_seconds,
    network_disagreement,
    network_round_loss,
)
from deco_experiments.runners.online import (
    build_regression_problem,
    gamma_star_stoch,
    project_rows,
    q_for_round,
    resolve_gamma,
    run_online_regression,
    run_spec,
)


def _clients_and_comparator(num_examples: int = 24):
    x, y, w_star = synthetic_regression_stream(num_examples=num_examples, num_features=4, seed=8)
    clients = partition_clients(x, y, num_clients=4, shuffle=False)
    return clients, w_star


def test_comparator_reductions_validation_and_training_helpers() -> None:
    x, y, _ = synthetic_regression_stream(num_examples=20, num_features=3, seed=2)
    weights = torch.zeros(3)
    assert absolute_loss(weights, x, y, reduction="none").shape == (20,)
    assert absolute_loss(weights, x, y, reduction="sum").ndim == 0
    with pytest.raises(ValueError, match="reduction"):
        absolute_loss(weights, x, y, reduction="median")
    with pytest.raises(ValueError, match="matrix"):
        fit_absolute_loss_comparator(x[0], y)
    with pytest.raises(ValueError, match="same number"):
        fit_absolute_loss_comparator(x, y[:3])
    with pytest.raises(ValueError, match="positive"):
        fit_absolute_loss_comparator(x, y, steps=0)

    clients = partition_clients(x, y, num_clients=2, shuffle=False)
    total = evaluate_network_absolute_loss(weights, clients.rounds())
    assert total >= 0


def test_metric_helpers_and_round_metrics_dict() -> None:
    states = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    x_round = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    y_round = torch.tensor([0.5, -0.5])
    assert network_disagreement(states) > 0
    assert absolute_round_loss(states, x_round, y_round).shape == (2,)
    assert network_round_loss(states, x_round, y_round) == pytest.approx(0.75)
    assert absolute_round_gradients(states, x_round, y_round).shape == states.shape
    assert comparator_round_loss(torch.ones(2), x_round, y_round).shape == (2,)
    assert estimate_eta_seconds(10.0, 2, 5) == 15.0
    assert estimate_eta_seconds(10.0, 0, 5) is None
    payload = RoundMetrics(1, 2.0, 1.0, 1.0, 0.1, 32, 1, 0.5).to_dict()
    assert payload["network_regret"] == 1.0


def test_q_schedules_projection_and_unknown_schedules() -> None:
    assert q_for_round({"kind": "none"}, 5) == 0
    assert q_for_round({"kind": "constant", "q": 3}, 5) == 3
    assert q_for_round({"kind": "linear", "c": 0.5}, 5) == 3
    with pytest.raises(ValueError, match="unknown q schedule"):
        q_for_round({"kind": "bad"}, 5)

    states = torch.tensor([[3.0, 4.0], [1.0, 0.0]])
    projected = project_rows(states, 2.0)
    assert torch.all(projected.norm(dim=1) <= 2.0 + 1.0e-6)
    assert project_rows(states, None) is states


def test_gamma_stoch_resolution() -> None:
    assert gamma_star_stoch(0.0, 0.5) == 1.0
    value = gamma_star_stoch(0.5, 0.25)
    assert 0.0 < value < 1.0
    assert resolve_gamma("stoch", compressor=TopKCompressor(k=2), dimension=4, spectral_gap=0.25) == value
    clipped = resolve_gamma(
        "stoch_clipped",
        compressor=UniformQuantizationCompressor(levels=1),
        dimension=4,
        spectral_gap=0.25,
    )
    assert clipped == gamma_star_stoch(0.75, 0.25)
    assert resolve_gamma(0.7, compressor=IdentityCompressor(), dimension=4, spectral_gap=0.25) == 0.7
    with pytest.raises(ValueError, match="alpha"):
        gamma_star_stoch(1.0, 0.5)
    with pytest.raises(ValueError, match="spectral_gap"):
        gamma_star_stoch(0.5, 0.0)


def test_online_regression_runs_multiple_methods_and_empty_rounds() -> None:
    clients, comparator = _clients_and_comparator()
    graph = make_graph("complete", clients.num_clients).weights.to(dtype=torch.float32)
    for method in ["dogd", "centralized", "local", "legacy_deco", "deco_ef"]:
        output = run_online_regression(
            clients,
            comparator,
            method=method,
            graph_weights=graph,
            compressor=TopKCompressor(k=1),
            potential=Potential(),
            schedule={"kind": "constant", "q": 1},
            max_rounds=2,
        )
        assert output.summary["rounds"] == 2
        assert len(output.metrics) == 2
        assert output.summary["cumulative_disagreement"] == pytest.approx(
            sum(metric.disagreement for metric in output.metrics)
        )
        if method in {"dogd", "centralized", "legacy_deco", "deco_ef"}:
            assert output.summary["transmitted_bits"] > 0
        if method == "local":
            assert output.summary["transmitted_bits"] == 0

    empty = run_online_regression(
        clients,
        comparator,
        method="local",
        graph_weights=graph,
        compressor=IdentityCompressor(),
        potential=Potential(),
        max_rounds=0,
    )
    assert empty.summary["rounds"] == 0
    with pytest.raises(ValueError, match="unknown method"):
        run_online_regression(
            clients,
            comparator,
            method="mystery",
            graph_weights=graph,
            compressor=IdentityCompressor(),
            potential=Potential(),
            max_rounds=1,
        )


def test_dogd_and_deco_ef_zero_loss_tail_converges_to_zero_disagreement() -> None:
    num_clients = 4
    horizon = 160
    labels = torch.tensor([1.0, -1.0, 1.0, -1.0])
    xs = []
    ys = []
    for label in labels:
        x_client = torch.zeros(horizon, 1)
        y_client = torch.zeros(horizon)
        x_client[0, 0] = 1.0
        y_client[0] = label
        xs.append(x_client)
        ys.append(y_client)

    clients = ClientStreams(xs, ys)
    graph = make_graph("ring", num_clients).weights.to(dtype=torch.float32)
    for method in ("dogd", "deco_ef"):
        output = run_online_regression(
            clients,
            torch.zeros(1),
            method=method,
            graph_weights=graph,
            compressor=IdentityCompressor(),
            potential=Potential(),
            schedule={"kind": "constant", "q": 1},
            gamma=1.0,
            eta0=1.0,
        )
        first_loss = output.metrics[0].cumulative_network_loss
        assert output.metrics[0].disagreement == 0.0
        assert output.metrics[1].disagreement > 0.0
        assert output.summary["final_disagreement"] < 1.0e-5
        assert output.summary["final_disagreement"] < 1.0e-3 * output.metrics[1].disagreement
        assert all(metric.cumulative_network_loss == pytest.approx(first_loss) for metric in output.metrics[1:])


def test_build_regression_problem_and_run_spec_without_comparator_checkpoint(tmp_path: Path) -> None:
    spec = RunSpec(
        experiment="runner",
        run_id="tiny",
        seed=4,
        output_dir=tmp_path / "tiny",
        dataset={"name": "synthetic", "num_examples": 24, "num_features": 4, "num_clients": 4},
        algorithm={"name": "local"},
        graph={"name": "ring"},
        comparator={"save": False},
        raw={"max_rounds": 2, "progress": False},
    )
    clients, comparator, meta = build_regression_problem(spec)
    assert clients.num_clients == 4
    assert comparator.shape == (4,)
    assert meta["name"] == "synthetic"

    result = run_spec(spec, device="cpu")
    assert result.summary["rounds"] == 2
    assert validate_run_outputs(spec.output_dir)["ok"]
    assert not (spec.output_dir / "comparator.pt").exists()

    no_comparator_spec = RunSpec(
        experiment="runner",
        run_id="tiny_no_comparator",
        seed=4,
        output_dir=tmp_path / "tiny_no_comparator",
        dataset={"name": "synthetic", "num_examples": 24, "num_features": 4, "num_clients": 4},
        algorithm={"name": "local"},
        graph={"name": "ring"},
        comparator={"enabled": False, "save": False},
        raw={"max_rounds": 2, "progress": False},
    )
    clients, comparator, meta = build_regression_problem(no_comparator_spec)
    assert clients.num_clients == 4
    assert comparator is None
    assert meta["comparator_enabled"] is False

    result = run_spec(no_comparator_spec, device="cpu")
    assert result.summary["rounds"] == 2
    assert "network_regret" not in result.summary
    assert "cumulative_comparator_loss" not in result.summary
    assert all(metric.network_regret is None for metric in result.metrics)
    first_metric = json.loads((no_comparator_spec.output_dir / "metrics.jsonl").read_text().splitlines()[0])
    assert "network_regret" not in first_metric
    assert "cumulative_comparator_loss" not in first_metric
    assert validate_run_outputs(no_comparator_spec.output_dir)["ok"]
    assert not (no_comparator_spec.output_dir / "comparator.pt").exists()
