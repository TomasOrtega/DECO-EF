"""Run Random-k on the synthetic compressor streams, trying larger k in order."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np
import torch

from deco_experiments.math.compressors import compressor_residual_alpha, make_compressor
from deco_experiments.math.graphs import make_graph
from deco_experiments.math.potentials import Potential
from deco_experiments.runners.online import gamma_star_stoch, run_online_regression
from run_synthetic_experiments import synthetic_problem, write_json

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/randomk"
REFERENCE_SUITE = ROOT / "results/synthetic_suite"
TRACE_FIELDS = (
    "round", "network_regret", "cumulative_network_loss",
    "cumulative_comparator_loss", "transmitted_bits", "gossip_substeps",
    "clipped_queries", "query_correction_sum", "query_correction_max", "disagreement",
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_one(k, seed, label, clients, comparator, environment, gamma, clip, resume):
    config = environment["config"]
    group = "synthetic" if clip else "clipping"
    path = OUTPUT / f"k{k:02d}" / group / "heterogeneous" / f"s{seed:02d}_{label}"
    if resume and path.with_suffix(".json").exists() and path.with_suffix(".npz").exists():
        saved = json.loads(path.with_suffix(".json").read_text())
        if saved.get("fingerprint") == environment["fingerprint"]:
            return saved
    torch.manual_seed(seed + 100000)
    compressor = make_compressor({"name": "randomk", "fraction": k / config["dimension"]})
    graph = make_graph(config["graph"], config["agents"], dtype=torch.float64)
    output = run_online_regression(
        clients, comparator, method="deco_ef", graph_weights=graph.weights,
        compressor=compressor, potential=Potential(name=config["potential"], epsilon=config["epsilon"], clip_query=clip),
        gamma=gamma, schedule=config["schedule"],
    )
    trace = {key: np.array([getattr(metric, key) for metric in output.metrics]) for key in TRACE_FIELDS}
    nonfinite = {key: int(np.flatnonzero(~np.isfinite(values))[0] + 1)
                 for key, values in trace.items() if not np.isfinite(values).all()}
    summary = {**output.summary, "fingerprint": environment["fingerprint"], "seed": seed,
               "group": group, "dataset": "heterogeneous", "label": label, "k": k,
               "agents": config["agents"], "dimension": config["dimension"],
               "gamma": gamma, "graph": config["graph"], "schedule": config["schedule"],
               "epsilon": config["epsilon"], "potential": config["potential"], "clip_query": clip,
               "compressor": {"name": "randomk", "fraction": k / config["dimension"]},
               "alpha_bound": compressor_residual_alpha(compressor, config["dimension"]),
               "comparator_norm": float(comparator.norm()), "nonfinite_fields": nonfinite,
               "status": "complete" if math.isfinite(output.summary["network_regret"]) else "nonfinite"}
    if summary["status"] == "nonfinite":
        summary["first_nonfinite_round"] = nonfinite["network_regret"]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), **trace)
    write_json(path.with_suffix(".json"), summary)
    print(f"k={k}/s{seed:02d}/{label}: regret={output.summary['network_regret']:.8g}", flush=True)
    return summary


def candidate(k, environment, resume):
    config = environment["config"]
    alpha = 1 - k / config["dimension"]
    graph = make_graph(config["graph"], config["agents"], dtype=torch.float64)
    gamma_safe = gamma_star_stoch(alpha, float(graph.metadata["spectral_gap"]))
    summary = {"k": k, "alpha_bound": alpha, "gamma_safe": gamma_safe, "practical_stable": True,
               "finite_trace_runs": 0, "run_count": 0, "seed_checks": []}
    for seed in range(config["seed_count"]):
        clients, comparator = synthetic_problem(
            agents=config["agents"], rounds=config["rounds"], dimension=config["dimension"],
            center_scale=config["center_scale"], noise_std=config["noise_std"], seed=seed,
        )
        identity = json.loads((REFERENCE_SUITE / "synthetic/heterogeneous" / f"s{seed:02d}_identity.json").read_text())
        assert identity["fingerprint"] == environment["reference_suite_fingerprint"]
        regret_limit = config["stability_regret_multiple"] * max(1, abs(identity["network_regret"]))
        seed_check = {"seed": seed, "identity_regret": identity["network_regret"], "regret_limit": regret_limit}
        for label, gamma, clip in (("randomk", config["gamma"], True),
                                   ("randomk_unclipped", config["gamma"], False),
                                   ("randomk_safe", gamma_safe, True)):
            run = run_one(k, seed, label, clients, comparator, environment, gamma, clip, resume)
            finite = not run["nonfinite_fields"]
            summary["run_count"] += 1
            summary["finite_trace_runs"] += int(finite)
            if label in ("randomk", "randomk_unclipped"):
                stable = finite and run["network_regret"] is not None and abs(run["network_regret"]) <= regret_limit
                seed_check[label] = {"finite_trace": finite, "regret": run["network_regret"], "stable": stable}
                summary["practical_stable"] &= stable
        summary["seed_checks"].append(seed_check)
    write_json(OUTPUT / f"k{k:02d}/stability.json", {"fingerprint": environment["fingerprint"], **summary})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = json.loads((ROOT / "configs/randomk.json").read_text())
    reference = json.loads((REFERENCE_SUITE / "environment.json").read_text())
    for path, digest in reference["input_sha256"].items():
        assert sha256(ROOT / path) == digest, f"Reference stream source changed: {path}"
    assert {key: config[key] for key in reference["config"]["synthetic"]} == reference["config"]["synthetic"]
    paths = sorted((ROOT / "deco_experiments").rglob("*.py"))
    paths += [Path(__file__), ROOT / "scripts/run_synthetic_experiments.py", ROOT / "configs/randomk.json", ROOT / "uv.lock", REFERENCE_SUITE / "environment.json"]
    paths += [REFERENCE_SUITE / "synthetic/heterogeneous" / f"s{seed:02d}_identity.json" for seed in range(config["seed_count"])]
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in paths}
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    environment = {"fingerprint": fingerprint, "reference_suite_fingerprint": reference["fingerprint"],
                   "input_sha256": hashes, "config": config, "python": sys.version,
                   "platform": platform.platform(), "numpy": np.__version__, "torch": torch.__version__}
    write_json(OUTPUT / "environment.json", environment)
    attempts = []
    for k in config["candidate_order"]:
        result = candidate(k, environment, not args.no_resume)
        attempts.append(result)
        if result["practical_stable"]:
            write_json(OUTPUT / "current.json", {"fingerprint": fingerprint, "selected_k": k,
                       "result_directory": f"k{k:02d}", "selection": config["selection"], "attempts": attempts})
            print(f"Selected Random-{k}: first candidate that passes the stated stability checks.")
            return
    raise RuntimeError("No candidate passed the stated numerical stability checks; inspect the saved runs.")


if __name__ == "__main__":
    main()
