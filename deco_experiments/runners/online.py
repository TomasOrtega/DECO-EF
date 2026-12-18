"""Online algorithm runners for DECO-EF experiment sweeps."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import torch

from .comparators import fit_absolute_loss_comparator
from .metrics import (
    RoundMetrics,
    absolute_round_gradients,
    comparator_round_loss,
    estimate_eta_seconds,
    network_round_loss,
    network_disagreement,
)
from ..core.config import RunSpec
from ..core.seed import set_global_seed
from ..data import (
    ClientStreams,
    iter_client_rounds,
    libsvm_dataset_metadata,
    make_stream_split,
    parse_libsvm,
    partition_clients,
    prepare_regression_features,
    standardize_targets,
    synthetic_heterogeneous_client_streams,
    synthetic_regression_stream,
)
from ..io.results import ResultWriter
from ..math.compressors import (
    Compressor,
    IdentityCompressor,
    compress_matrix_rows,
    compressor_residual_alpha,
    make_compressor,
)
from ..math.graphs import make_graph
from ..math.potentials import ExponentialPotential, Potential, make_potential


@dataclass(frozen=True)
class OnlineRunOutput:
    summary: dict[str, Any]
    metrics: list[RoundMetrics]
    final_states: torch.Tensor


def run_spec(spec: RunSpec, *, device: str | None = None) -> OnlineRunOutput:
    set_global_seed(spec.seed)
    writer = ResultWriter(spec.output_dir)
    writer.write_config(spec.to_dict())
    writer.write_metadata({"device": device or "cpu", "dataset": spec.dataset, "seed": spec.seed})

    clients, comparator_weights, dataset_meta = build_regression_problem(spec, device=device)
    if comparator_weights is not None and bool(spec.comparator.get("save", True)):
        torch.save(
            {
                "weights": comparator_weights.detach().cpu(),
                "dataset": dataset_meta,
                "comparator_config": spec.comparator,
                "seed": spec.seed,
            },
            spec.output_dir / "comparator.pt",
        )
    graph_config = dict(spec.graph or {})
    graph = make_graph(
        str(graph_config.get("name", graph_config.get("kind", "ring"))),
        clients.num_clients,
        rows=graph_config.get("rows"),
        cols=graph_config.get("cols"),
        dtype=torch.float32,
    )
    compressor = make_compressor(spec.compressor)
    algorithm = dict(spec.algorithm or {})
    if str(algorithm.get("name", "")).lower() in {"uncompressed_deco", "deco", "legacy_deco", "original_deco"}:
        compressor = IdentityCompressor()
    potential = make_potential(algorithm.get("potential", spec.raw.get("potential", {})))
    gamma = resolve_gamma(
        algorithm.get("gamma", spec.raw.get("gamma", 1.0)),
        compressor=compressor,
        dimension=clients.num_features,
        spectral_gap=float(graph.metadata["spectral_gap"]),
    )
    output = run_online_regression(
        clients,
        comparator_weights,
        method=str(algorithm.get("name", algorithm.get("kind", "deco_ef"))),
        graph_weights=graph.weights,
        compressor=compressor,
        potential=potential,
        schedule=spec.schedule,
        gamma=gamma,
        eta0=float(algorithm.get("eta0", spec.raw.get("eta0", 1.0))),
        legacy_deco_version=str(algorithm.get("version", spec.raw.get("version", "ii"))),
        l2_radius=algorithm.get("l2_radius"),
        max_rounds=spec.raw.get("max_rounds"),
        progress=bool(spec.raw.get("progress", False)),
        result_writer=writer,
    )
    summary = dict(output.summary)
    summary.update(
        {
            "experiment": spec.experiment,
            "run_id": spec.run_id,
            "seed": spec.seed,
            "dataset": dataset_meta,
            "algorithm": spec.algorithm,
            "graph": graph.metadata,
            "compressor": {"name": getattr(compressor, "name", type(compressor).__name__)},
            "gamma": gamma,
        }
    )
    writer.write_summary(summary)
    writer.write_metadata({"device": device or "cpu", "dataset": dataset_meta, "seed": spec.seed, "status": "complete"})
    return OnlineRunOutput(summary, output.metrics, output.final_states)


def build_regression_problem(
    spec: RunSpec,
    *,
    device: str | None = None,
) -> tuple[ClientStreams, torch.Tensor | None, dict[str, Any]]:
    dataset = dict(spec.dataset or {})
    name = str(dataset.get("name", "synthetic"))
    comparator_enabled = bool(spec.comparator.get("enabled", spec.comparator.get("compute", True)))
    if name in {"synthetic_heterogeneous", "heterogeneous_synthetic"}:
        clients, w_star, meta = synthetic_heterogeneous_client_streams(
            num_clients=int(dataset.get("num_clients", spec.raw.get("num_clients", 20))),
            num_rounds=int(dataset.get("num_rounds", dataset.get("rounds", 3000))),
            num_features=int(dataset.get("num_features", 20)),
            center_scale=float(dataset.get("center_scale", 1.5)),
            noise_std=float(dataset.get("noise_std", 0.03)),
            seed=spec.seed,
        )
        meta = {**meta, "comparator_enabled": comparator_enabled}
        if not comparator_enabled:
            w_star = None
        comparator_weights = None if w_star is None else w_star.to(dtype=torch.float32)
        return clients, comparator_weights, meta
    if name in {"synthetic", "tiny", "smoke"}:
        x, y, w_star = synthetic_regression_stream(
            num_examples=int(dataset.get("num_examples", 96)),
            num_features=int(dataset.get("num_features", 8)),
            noise_std=float(dataset.get("noise_std", 0.03)),
            seed=spec.seed,
        )
        if not comparator_enabled:
            w_star = None
        meta: dict[str, Any] = {
            "name": name,
            "num_examples": int(x.shape[0]),
            "num_features": int(x.shape[1]),
            "comparator_enabled": comparator_enabled,
        }
    else:
        source = dataset.get("path") or dataset.get("source") or dataset.get("url") or name
        registry_meta = libsvm_dataset_metadata(str(source)) if str(source) in {
            "abalone",
            "cadata",
            "cpusmall",
            "space_ga",
            "year_prediction_msd",
        } else {}
        x, y = parse_libsvm(
            source,
            num_features=dataset.get("num_features", registry_meta.get("num_features")),
            cache_dir=dataset.get("cache_dir", "data/libsvm"),
            allow_download=bool(dataset.get("allow_download", False)),
            allow_insecure_ssl=bool(dataset.get("allow_insecure_ssl", False)),
            max_examples=dataset.get("max_examples"),
        )
        column_standardize = bool(dataset.get("standardize", False))
        x, prep = prepare_regression_features(x, standardize=column_standardize)
        target_stats: dict[str, Any] = {"standardize": False}
        if bool(dataset.get("standardize_targets", False)):
            y, target_mean, target_scale = standardize_targets(y)
            target_stats = {
                "standardize": True,
                "mean": float(target_mean.cpu()),
                "scale": float(target_scale.cpu()),
            }
        shuffle_stream = bool(dataset.get("shuffle", True))
        split = make_stream_split(
            x,
            y,
            eval_fraction=float(dataset.get("eval_fraction", 0.0)),
            seed=spec.seed,
            shuffle=shuffle_stream,
        )
        x, y = split.train_x, split.train_y
        comparator_loss = None
        if comparator_enabled:
            comparator = fit_absolute_loss_comparator(
                x,
                y,
                l2_radius=spec.comparator.get("l2_radius"),
                lr=float(spec.comparator.get("lr", 0.05)),
                steps=int(spec.comparator.get("steps", 500)),
                seed=spec.seed,
                device=device,
                progress=bool(spec.raw.get("progress", False)),
            )
            w_star = comparator.weights
            comparator_loss = comparator.final_loss
        else:
            w_star = None
        meta = {
            "name": name,
            "source": str(source),
            "source_url": registry_meta.get("url"),
            "num_examples": int(x.shape[0]),
            "num_features": int(x.shape[1]),
            "preprocessing": {k: str(v) if hasattr(v, "shape") else v for k, v in prep.items()},
            "target_preprocessing": target_stats,
            "comparator_enabled": comparator_enabled,
        }
        if comparator_loss is not None:
            meta["comparator_final_loss"] = comparator_loss
    num_clients = int(dataset.get("num_clients", spec.raw.get("num_clients", 20)))
    clients = partition_clients(
        x,
        y,
        num_clients=num_clients,
        mode=str(dataset.get("partition", "round_robin")),
        seed=spec.seed,
        shuffle=bool(dataset.get("shuffle", True)),
    )
    comparator_weights = None if w_star is None else w_star.to(dtype=torch.float32)
    return clients, comparator_weights, meta


def resolve_gamma(
    raw_gamma: Any,
    *,
    compressor: Compressor,
    dimension: int,
    spectral_gap: float,
) -> float:
    """Resolve numeric or theory-guided compressed-gossip step sizes.

    ``spectral_gap`` is ``mu = 1 - rho``, where ``rho`` is the mean-zero
    contraction factor of the gossip matrix.
    """

    if isinstance(raw_gamma, str):
        key = raw_gamma.lower().replace("-", "_")
        if key in {"stoch", "gamma_stoch", "gamma_star_stoch"}:
            alpha = compressor_residual_alpha(compressor, dimension)
            return gamma_star_stoch(alpha, spectral_gap)
        if key in {"stoch_clipped", "gamma_stoch_clipped", "gamma_star_stoch_clipped"}:
            alpha = compressor_residual_alpha(compressor, dimension)
            clipped_alpha = min(alpha, 1.0 - 1.0 / max(2.0, float(dimension)))
            return gamma_star_stoch(clipped_alpha, spectral_gap)
    return float(raw_gamma)


def gamma_star_stoch(alpha_stoch: float, spectral_gap: float) -> float:
    """Theory-guided step size using the spectral gap ``mu = 1 - rho``."""

    if not 0.0 <= alpha_stoch < 1.0:
        raise ValueError(f"gamma^stoch requires alpha in [0, 1); got {alpha_stoch}")
    if not 0.0 < spectral_gap <= 1.0:
        raise ValueError(f"gamma^stoch requires spectral_gap in (0, 1]; got {spectral_gap}")
    if alpha_stoch == 0.0:
        return 1.0
    sigma = alpha_stoch**0.5
    return min(1.0, (1.0 - sigma) / (2.0 * sigma * (1.0 + 4.0 / spectral_gap) + spectral_gap / 2.0))


def run_online_regression(
    clients: ClientStreams,
    comparator_weights: torch.Tensor | None,
    *,
    method: str,
    graph_weights: torch.Tensor,
    compressor: Compressor,
    potential: Potential,
    schedule: dict[str, Any] | None = None,
    gamma: float = 1.0,
    eta0: float = 1.0,
    legacy_deco_version: str = "ii",
    l2_radius: float | None = None,
    max_rounds: int | None = None,
    progress: bool = False,
    result_writer: ResultWriter | None = None,
) -> OnlineRunOutput:
    schedule = dict(schedule or {"kind": "constant", "q": 1})
    method_key = method.lower().replace("-", "_")
    n = clients.num_clients
    d = clients.num_features
    numeric_dtype = torch.float64
    states = torch.zeros((n, d), dtype=numeric_dtype)
    grad_sums = torch.zeros_like(states)
    trackers = torch.zeros_like(states)
    central_grad_sum = torch.zeros(d, dtype=numeric_dtype)
    legacy_rewards = torch.zeros_like(states)
    legacy_wealths = torch.ones(n, dtype=numeric_dtype)
    graph_weights = graph_weights.to(dtype=numeric_dtype)
    comparator_weights = None if comparator_weights is None else comparator_weights.to(dtype=numeric_dtype)
    has_comparator = comparator_weights is not None

    rounds = list(iter_client_rounds(clients, drop_last=True))
    if max_rounds is not None:
        rounds = rounds[: int(max_rounds)]
    iterator = enumerate(rounds, start=1)
    if progress:
        try:
            from tqdm.auto import tqdm

            iterator = tqdm(iterator, total=len(rounds), desc=method_key)
        except Exception:
            pass

    cumulative_network_loss = 0.0
    cumulative_comparator_loss = 0.0 if has_comparator else None
    transmitted_bits = 0
    gossip_substeps = 0
    metrics: list[RoundMetrics] = []
    clipped_queries = 0
    query_correction_sum = 0.0
    query_correction_max = 0.0
    projection_events = 0
    max_preprojection_norm = 0.0
    started = perf_counter()

    def project_decisions(candidate):
        nonlocal projection_events, max_preprojection_norm
        norms = candidate.norm(dim=1)
        max_preprojection_norm = max(max_preprojection_norm, float(norms.max()))
        if l2_radius is not None:
            projection_events += int((norms > l2_radius).sum())
        return project_rows(candidate, l2_radius)

    for t, (x_round, y_round) in iterator:
        x_round = x_round.to(dtype=numeric_dtype)
        y_round = y_round.to(dtype=numeric_dtype)
        prediction_disagreement = network_disagreement(states)
        if method_key in {"deco_ef", "deco", "uncompressed_deco"}:
            corrections = (grad_sums.norm(dim=1) - (t - 1)).clamp_min(0)
            clipped_queries += int((corrections > 1e-12).sum())
            query_correction_sum += float(corrections.sum())
            query_correction_max = max(query_correction_max, float(corrections.max()))
        round_network_loss = network_round_loss(states, x_round, y_round)
        gradients = absolute_round_gradients(states, x_round, y_round)
        cumulative_network_loss += float(round_network_loss.cpu())
        if comparator_weights is not None and cumulative_comparator_loss is not None:
            comp_losses = comparator_round_loss(comparator_weights, x_round, y_round)
            cumulative_comparator_loss += float(comp_losses.mean().cpu())
            network_regret = cumulative_network_loss - cumulative_comparator_loss
        else:
            network_regret = None

        if method_key in {"dogd", "decentralized_ogd"}:
            eta = eta0 / (t**0.5)
            states = states - eta * gradients
            q = q_for_round(schedule, t)
            for _ in range(q):
                states = graph_weights.matmul(states)
                transmitted_bits += 32 * d * n
                gossip_substeps += 1
            states = project_decisions(states)
        elif method_key == "dc_dogd":
            messages, bits, _ = compress_matrix_rows(states - trackers, compressor)
            trackers += messages
            states = project_decisions(
                states + gamma * (graph_weights.matmul(trackers) - trackers)
                - eta0 / math.sqrt(t) * gradients,
            )
            transmitted_bits += bits
            gossip_substeps += 1
        elif method_key in {"centralized", "centralized_coin_betting", "centralized_cb"}:
            central_grad_sum = central_grad_sum + gradients.mean(dim=0)
            prediction = potential.predict(central_grad_sum, t)
            states = prediction.repeat(n, 1)
            transmitted_bits += 32 * d * n
        elif method_key in {"choco_sgd", "choco_online"}:
            states -= (eta0 / math.sqrt(t)) * gradients
            q = q_for_round(schedule, t)
            for _ in range(q):
                states += gamma * (graph_weights.matmul(trackers) - trackers)
                messages, bits, _ = compress_matrix_rows(states - trackers, compressor)
                trackers += messages
                transmitted_bits += bits
                gossip_substeps += 1
            states = project_decisions(states)
        elif method_key in {"local", "local_no_communication", "no_communication"}:
            grad_sums = grad_sums + gradients
            states = torch.stack([potential.predict(grad_sums[i], t) for i in range(n)], dim=0)
        elif method_key in {"legacy_deco", "original_deco"}:
            outcomes = -gradients
            hat_wealths = legacy_wealths + outcomes.mul(states).sum(dim=1)
            hat_rewards = legacy_rewards + outcomes
            q = q_for_round(schedule, t)
            for substep in range(q):
                source_wealths = hat_wealths if substep == 0 else legacy_wealths
                source_rewards = hat_rewards if substep == 0 else legacy_rewards
                legacy_wealths = graph_weights.matmul(source_wealths)
                legacy_rewards = graph_weights.matmul(source_rewards)
                transmitted_bits += 32 * (d + 1) * n
                gossip_substeps += 1
            if q == 0:
                legacy_wealths = hat_wealths
                legacy_rewards = hat_rewards
            states = legacy_deco_predictions(
                legacy_rewards,
                legacy_wealths,
                t,
                potential=potential,
                version=legacy_deco_version,
            )
        elif method_key in {"deco_ef", "deco", "uncompressed_deco"}:
            grad_sums = grad_sums + gradients
            q = q_for_round(schedule, t)
            for _ in range(q):
                deltas = grad_sums - trackers
                messages, bits, _ = compress_matrix_rows(deltas, compressor)
                trackers = trackers + messages
                mixed_trackers = graph_weights.matmul(trackers)
                grad_sums = grad_sums + gamma * (mixed_trackers - trackers)
                transmitted_bits += bits
                gossip_substeps += 1
            states = torch.stack([potential.predict(grad_sums[i], t) for i in range(n)], dim=0)
        else:
            raise ValueError(f"unknown method {method!r}")

        elapsed = perf_counter() - started
        round_metrics = RoundMetrics(
            round=t,
            cumulative_network_loss=cumulative_network_loss,
            cumulative_comparator_loss=cumulative_comparator_loss,
            network_regret=network_regret,
            disagreement=prediction_disagreement,
            transmitted_bits=transmitted_bits,
            gossip_substeps=gossip_substeps,
            elapsed_seconds=elapsed,
            eta_seconds_remaining=estimate_eta_seconds(elapsed, t, len(rounds)),
            clipped_queries=clipped_queries,
            query_correction_sum=query_correction_sum,
            query_correction_max=query_correction_max,
        )
        metrics.append(round_metrics)
        if result_writer is not None:
            result_writer.append_metrics(round_metrics.to_dict())

    final = (
        metrics[-1]
        if metrics
        else RoundMetrics(0, 0.0, cumulative_comparator_loss, None, 0.0, transmitted_bits, gossip_substeps, 0.0)
    )
    summary = {
        "method": method_key,
        "rounds": final.round,
        "cumulative_network_loss": final.cumulative_network_loss,
        "cumulative_disagreement": sum(metric.disagreement for metric in metrics),
        "final_disagreement": final.disagreement,
        "transmitted_bits": final.transmitted_bits,
        "gossip_substeps": final.gossip_substeps,
        "elapsed_seconds": final.elapsed_seconds,
        "clipped_queries": clipped_queries,
        "query_count": n * len(rounds),
        "query_correction_sum": query_correction_sum,
        "query_correction_max": query_correction_max,
        "projection_events": projection_events,
        "max_preprojection_norm": max_preprojection_norm,
    }
    if final.cumulative_comparator_loss is not None:
        summary["cumulative_comparator_loss"] = final.cumulative_comparator_loss
    if final.network_regret is not None:
        summary["network_regret"] = final.network_regret
    return OnlineRunOutput(summary, metrics, states.detach().cpu())


def legacy_deco_predictions(
    rewards: torch.Tensor,
    wealths: torch.Tensor,
    t: int,
    *,
    potential: Potential,
    version: str = "ii",
) -> torch.Tensor:
    version_key = version.lower()
    if version_key in {"2", "ii", "h"}:
        return torch.stack([legacy_deco_h(rewards[i], t, potential=potential) for i in range(rewards.shape[0])], dim=0)
    if version_key in {"1", "i", "wealth"}:
        return legacy_deco_beta(rewards, t, potential=potential) * wealths.reshape(-1, 1)
    raise ValueError("legacy DECO version must be 'i' or 'ii'")


def legacy_deco_h(reward: torch.Tensor, t: int, *, potential: Potential) -> torch.Tensor:
    if t < 1:
        return torch.zeros_like(reward)
    norm = reward.norm()
    if float(norm.cpu()) <= 1.0e-12:
        return torch.zeros_like(reward)
    name = potential.name.lower().replace("-", "_")
    safe_norm = norm
    if name == "exponential":
        return ExponentialPotential(potential.epsilon).bet(reward, t + 1)
    if name in {"kt", "krichevsky_trofimov"}:
        safe_norm = torch.clamp(norm, max=max(0.0, float(t) - 1.0e-9))
        magnitude = (safe_norm / float(t)) * legacy_kt_potential(safe_norm, t - 1)
    elif name in {"shifted_exp", "shifted_exponential", "exp"}:
        magnitude = torch.tanh(norm / float(t)) * legacy_exponential_potential(norm, t - 1)
    else:
        raise ValueError(f"unknown potential {potential.name!r}")
    return magnitude.to(dtype=reward.dtype, device=reward.device) * reward / norm.clamp_min(1.0e-12)


def legacy_deco_beta(rewards: torch.Tensor, t: int, *, potential: Potential) -> torch.Tensor:
    if t < 1:
        return torch.zeros_like(rewards)
    name = potential.name.lower().replace("-", "_")
    if name in {"kt", "krichevsky_trofimov"}:
        return rewards / float(t)
    if name == "exponential":
        return torch.tanh(rewards / float(t + 1))
    if name in {"shifted_exp", "shifted_exponential", "exp"}:
        return torch.tanh(rewards / float(t))
    raise ValueError(f"unknown potential {potential.name!r}")


def legacy_exponential_potential(reward: torch.Tensor, t: int) -> torch.Tensor:
    reward64 = reward.to(dtype=torch.float64)
    if t == 0:
        return torch.ones_like(reward64)
    return torch.exp(reward64.square() / (2.0 * float(t))) / math.sqrt(float(t))


def legacy_kt_potential(reward: torch.Tensor, t: int) -> torch.Tensor:
    reward64 = reward.abs().to(dtype=torch.float64)
    if t == 0:
        return torch.ones_like(reward64)
    safe_reward = reward64.clamp(max=float(t) + 1.0 - 1.0e-9)
    a = (float(t) + 1.0 + safe_reward) / 2.0
    b = (float(t) + 1.0 - safe_reward) / 2.0
    log_value = float(t) * math.log(2.0) - math.log(math.pi) + torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
    return torch.exp(log_value)


def q_for_round(schedule: dict[str, Any], t: int) -> int:
    kind = str(schedule.get("kind", "constant")).lower().replace("-", "_")
    if kind in {"none", "no_gossip", "zero"}:
        return 0
    if kind in {"constant", "q"}:
        return max(0, int(schedule.get("q", schedule.get("value", 1))))
    if kind == "budget":
        total, horizon = int(schedule["total"]), int(schedule["horizon"])
        return total // horizon + int(t <= total % horizon)
    if kind in {"linear", "ceil_ct"}:
        return max(0, math.ceil(float(schedule.get("c", 1.0)) * (t + int(schedule.get("offset", 0)))))
    raise ValueError(f"unknown q schedule {kind!r}")


def project_rows(states: torch.Tensor, radius: float | None) -> torch.Tensor:
    if radius is None:
        return states
    norms = states.norm(dim=1, keepdim=True)
    scales = torch.clamp(float(radius) / torch.clamp(norms, min=1.0e-12), max=1.0)
    return states * scales


def run_smoke(output_dir: Path) -> OnlineRunOutput:
    spec = RunSpec(
        experiment="smoke",
        run_id="synthetic_deco_ef",
        seed=0,
        output_dir=output_dir,
        dataset={"name": "synthetic", "num_examples": 48, "num_features": 6, "num_clients": 4},
        algorithm={"name": "deco_ef", "potential": {"name": "exponential"}, "gamma": 1.0},
        graph={"name": "ring"},
        compressor={"name": "topk", "fraction": 0.5},
        schedule={"kind": "constant", "q": 1},
        raw={"max_rounds": 8, "progress": False, "num_clients": 4},
    )
    return run_spec(spec, device="cpu")
