"""Run the quantization and topology diagnostic on paired synthetic streams."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import torch

from deco_experiments.math.compressors import compressor_residual_alpha, make_compressor
from deco_experiments.math.graphs import make_graph
from deco_experiments.math.potentials import Potential
from deco_experiments.runners.online import run_online_regression
from run_synthetic_experiments import synthetic_problem, write_json

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/compression_diagnostic.json"
OUTPUT = ROOT / "results/compression_diagnostic"
TRACE_FIELDS = (
    "round", "network_regret", "cumulative_network_loss", "cumulative_comparator_loss",
    "transmitted_bits", "gossip_substeps", "clipped_queries", "query_correction_sum",
    "query_correction_max", "disagreement",
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_environment():
    paths = sorted((ROOT / "deco_experiments").rglob("*.py"))
    paths += [Path(__file__), CONFIG, ROOT / "scripts/run_synthetic_experiments.py", ROOT / "uv.lock"]
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in paths}
    return {
        "fingerprint": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        "input_sha256": hashes, "config": json.loads(CONFIG.read_text()),
        "python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "torch": torch.__version__,
        "simulation_dtype": "float64", "payload_value_bits": 32,
        "stream_generation": "Original float32 seeded Gaussian draws; normalize rows and generating comparator in float64; preserve generated noise.",
        "disagreement": "Mean squared distance of current predictions from their agent mean, before the round loss.",
        "payload": "Broadcast payload per sender; link deliveries multiply by the graph's external degree.",
    }


def run_seed(seed, environment, output=OUTPUT, resume=True):
    torch.set_num_threads(1)
    start = perf_counter()
    config = environment["config"]
    clients, comparator = synthetic_problem(
        agents=config["agents"], rounds=config["rounds"], dimension=config["dimension"],
        center_scale=config["center_scale"], noise_std=config["noise_std"], seed=seed,
    )
    digest = hashlib.sha256()
    for x, y in zip(clients.xs, clients.ys):
        digest.update(x.numpy().tobytes())
        digest.update(y.numpy().tobytes())
    data = {"fingerprint": environment["fingerprint"], "seed": seed, "stream_sha256": digest.hexdigest(),
            "comparator_weights": comparator.tolist(), "comparator_norm": float(comparator.norm()),
            "comparator": config["comparator"], "agents": config["agents"], "rounds": config["rounds"],
            "dimension": config["dimension"], "center_scale": config["center_scale"], "noise_std": config["noise_std"]}
    write_json(output / "data" / f"s{seed:03d}.json", data)
    for variant in config["variants"]:
        path = output / "runs" / f"s{seed:03d}_{variant['label']}"
        if resume and path.with_suffix(".json").exists() and path.with_suffix(".npz").exists():
            saved = json.loads(path.with_suffix(".json").read_text())
            if saved.get("fingerprint") == environment["fingerprint"] and saved.get("stream_sha256") == data["stream_sha256"]:
                continue
        graph = make_graph(**variant["graph"], n=config["agents"], dtype=torch.float64)
        compressor = make_compressor(variant["compressor"])
        torch.manual_seed(seed + 100000)
        result = run_online_regression(
            clients, comparator, method="deco_ef", graph_weights=graph.weights, compressor=compressor,
            potential=Potential(name=config["potential"], epsilon=config["epsilon"]),
            gamma=config["gamma"], schedule=config["schedule"],
        )
        trace = {key: np.array([getattr(metric, key) for metric in result.metrics]) for key in TRACE_FIELDS}
        trace["cumulative_disagreement"] = np.cumsum(trace["disagreement"])
        nonfinite = {key: int(np.flatnonzero(~np.isfinite(value))[0] + 1)
                     for key, value in trace.items() if not np.isfinite(value).all()}
        summary = {
            **result.summary, **data, "label": variant["label"], "data_seed": seed, "compressor_seed": seed + 100000,
            "method": "deco_ef", "potential": config["potential"], "epsilon": config["epsilon"],
            "gamma": config["gamma"], "schedule": config["schedule"], "clip_query": True,
            "graph": variant["graph"], "graph_metadata": graph.metadata, "compressor": variant["compressor"],
            "alpha_bound": compressor_residual_alpha(compressor, config["dimension"]),
            "nonfinite_fields": nonfinite, "status": "complete" if not nonfinite else "nonfinite",
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_suffix(".npz"), **trace)
        write_json(path.with_suffix(".json"), summary)
    return {"seed": seed, "elapsed_seconds": perf_counter() - start}


def mean_sd(values):
    return {"mean": float(np.mean(values)), "sample_sd": float(np.std(values, ddof=1))}


def build_report(environment, output=OUTPUT):
    config = environment["config"]
    expected_fields = (*TRACE_FIELDS, "cumulative_disagreement")
    summaries, traces, aggregates = {}, {}, {}
    report = {"fingerprint": environment["fingerprint"], "seed_count": len(config["seeds"]),
              "run_count": 0, "finite_run_count": 0, "variants": {}, "paired_vs_exact": {}}
    for variant in config["variants"]:
        label = variant["label"]
        summaries[label], traces[label] = [], []
        for seed in config["seeds"]:
            path = output / "runs" / f"s{seed:03d}_{label}"
            summary = json.loads(path.with_suffix(".json").read_text())
            assert summary["fingerprint"] == environment["fingerprint"] and summary["seed"] == seed
            with np.load(path.with_suffix(".npz")) as archive:
                trace = {key: archive[key] for key in expected_fields}
            assert all(len(value) == config["rounds"] for value in trace.values())
            finite = all(np.isfinite(value).all() for value in trace.values())
            report["run_count"] += 1
            report["finite_run_count"] += int(finite)
            if not finite:
                raise ValueError(f"Nonfinite diagnostic: {path}; raw results retained")
            summaries[label].append(summary)
            traces[label].append(trace)
        for key in expected_fields:
            stack = np.stack([trace[key] for trace in traces[label]])
            aggregates[f"{label}__{key}_mean"] = stack.mean(axis=0)
            aggregates[f"{label}__{key}_sd"] = stack.std(axis=0, ddof=1)
        report["variants"][label] = {
            key: mean_sd([trace[key][-1] for trace in traces[label]])
            for key in ("network_regret", "cumulative_network_loss", "cumulative_comparator_loss", "cumulative_disagreement", "disagreement", "transmitted_bits")
        }
        report["variants"][label].update(
            graph=variant["graph"], compressor=variant["compressor"], graph_metadata=summaries[label][0]["graph_metadata"],
            clipped_queries=sum(row["clipped_queries"] for row in summaries[label]),
            query_correction_max=max(row["query_correction_max"] for row in summaries[label]),
        )
    exact = traces["complete_identity"]
    for label in traces:
        paired_regret, paired_loss = [], []
        for index, trace in enumerate(traces[label]):
            assert summaries[label][index]["stream_sha256"] == summaries["complete_identity"][index]["stream_sha256"]
            np.testing.assert_array_equal(trace["cumulative_comparator_loss"], exact[index]["cumulative_comparator_loss"])
            paired_regret.append(float(trace["network_regret"][-1] - exact[index]["network_regret"][-1]))
            paired_loss.append(float(trace["cumulative_network_loss"][-1] - exact[index]["cumulative_network_loss"][-1]))
        np.testing.assert_allclose(paired_regret, paired_loss, rtol=1e-10, atol=1e-10)
        report["paired_vs_exact"][label] = {**mean_sd(paired_regret), "seeds": config["seeds"],
                                           "regret_differences": paired_regret, "loss_differences": paired_loss}
    write_json(output / "report.json", report)
    np.savez_compressed(output / "aggregate_traces.npz", **aggregates)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, action="append", help="Run selected full-protocol seeds; omit to run all 100.")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    environment = build_environment()
    seeds = args.seed if args.seed is not None else environment["config"]["seeds"]
    if not set(seeds).issubset(environment["config"]["seeds"]):
        parser.error("seed outside the configured protocol")
    write_json(OUTPUT / "environment.json", environment)
    if not args.report_only:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(run_seed, seed, environment, OUTPUT, not args.no_resume) for seed in seeds]
            for future in as_completed(futures):
                result = future.result()
                print(f"Seed {result['seed']:03d}: seven runs in {result['elapsed_seconds']:.2f}s", flush=True)
    if args.seed is None:
        report = build_report(environment)
        print(f"Saved {report['finite_run_count']}/{report['run_count']} finite runs; fingerprint {environment['fingerprint']}", flush=True)


if __name__ == "__main__":
    main()
