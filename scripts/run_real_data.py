"""Evaluate real streams and select each baseline rate after the full sweep."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np
import torch

from deco_experiments.data import libsvm_dataset_metadata, parse_libsvm
from deco_experiments.math.compressors import make_compressor
from deco_experiments.math.graphs import make_graph
from deco_experiments.math.potentials import Potential
from deco_experiments.runners.online import run_online_regression
from run_synthetic_experiments import clients_from_arrays, fit_lad, write_json

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/real_data"
TRACE_FIELDS = (
    "round", "network_regret", "cumulative_network_loss",
    "cumulative_comparator_loss", "transmitted_bits", "gossip_substeps",
    "clipped_queries", "query_correction_sum", "query_correction_max", "disagreement",
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_dataset(dataset):
    source = ROOT / "data/libsvm" / dataset
    x, y = parse_libsvm(source)
    x, y = x.double(), y.double()
    x /= x.norm(dim=1, keepdim=True).clamp_min(1.0)
    meta = {"dataset": dataset, "rows": len(y), "dimension": x.shape[1],
            "feature_standardization": False, "target_standardization": False,
            "intercept": False, "row_radius": 1.0,
            "target_min": float(y.min()), "target_max": float(y.max()),
            "dataset_sha256": sha256(source), "source_url": libsvm_dataset_metadata(dataset)["url"],
            "preprocessing": "Original feature columns projected onto the unit ball; unchanged targets."}
    return x, y, meta


def evaluation_indices(rows, agents, seed):
    complete_rows = rows // agents * agents
    return torch.randperm(rows, generator=torch.Generator().manual_seed(seed))[:complete_rows]


def evaluate(clients, comparator, label, seed, config, eta=1.0):
    method = label if label in config["methods"] or label == "centralized" else "deco_ef"
    compressor = {"name": "identity"} if label in ("dogd", "uncompressed") else {"name": "uniform_quantization", "b": config["bits_per_coordinate"]}
    potential = "kt" if label == "deco_kt" else config["potential"]
    projection_radius = config["baseline_radius"] if method in ("dc_dogd", "choco_sgd") else None
    torch.manual_seed(seed + 100000)
    output = run_online_regression(
        clients, comparator, method=method,
        graph_weights=make_graph(config["graph"], config["agents"], dtype=torch.float64).weights,
        compressor=make_compressor(compressor),
        potential=Potential(name=potential, epsilon=config["epsilon"]),
        gamma=config["gamma"], eta0=eta,
        l2_radius=projection_radius,
        schedule={"kind": "constant", "q": 1},
    )
    trace = {key: np.array([getattr(metric, key) for metric in output.metrics]) for key in TRACE_FIELDS}
    nonfinite = {key: int(np.flatnonzero(~np.isfinite(values))[0] + 1)
                 for key, values in trace.items() if not np.isfinite(values).all()}
    summary = {**output.summary, "label": label, "method": method, "eta0": eta,
               "potential": potential, "epsilon": config["epsilon"], "compressor": compressor,
               "gamma": config["gamma"] if method in ("deco_ef", "dc_dogd", "choco_sgd") else None,
               "projection_radius": projection_radius,
               "nonfinite_fields": nonfinite,
               "status": "complete" if math.isfinite(output.summary["network_regret"]) else "nonfinite"}
    return summary, trace


def prepare_seed(dataset, seed, x, y, environment, resume):
    config = environment["config"]
    indices = evaluation_indices(len(y), config["agents"], seed)
    path = OUTPUT / "real" / dataset / f"comparator_s{seed:02d}.json"
    meta = json.loads(path.read_text()) if path.exists() else {}
    if resume and meta.get("fingerprint") == environment["fingerprint"] and meta.get("stream_indices") == indices.tolist():
        comparator = torch.tensor(meta["weights"], dtype=torch.float64)
    else:
        comparator, meta = fit_lad(x[indices], y[indices])
        meta.update(stream_indices=indices.tolist(), fingerprint=environment["fingerprint"], dataset=dataset, seed=seed)
        write_json(path, meta)
    assert meta["norm"] <= config["baseline_radius"], "Raw comparator is outside the compressed baselines' domain."
    return clients_from_arrays(x[indices], y[indices], config["agents"]), comparator, path


def run_seed(dataset, seed, x, y, environment, resume):
    config = environment["config"]
    fingerprint = environment["fingerprint"]
    base = OUTPUT / "real" / dataset
    sweep_path = OUTPUT / "sweep" / dataset / f"s{seed:02d}"
    if resume and sweep_path.with_suffix(".json").exists() and sweep_path.with_suffix(".npz").exists():
        saved = json.loads(sweep_path.with_suffix(".json").read_text())
        refs = [base / f"s{seed:02d}_{label}" for label in config["reference_methods"]]
        if saved.get("fingerprint") == fingerprint and all(
            path.with_suffix(".json").exists() and path.with_suffix(".npz").exists()
            and json.loads(path.with_suffix(".json").read_text()).get("fingerprint") == fingerprint
            for path in refs
        ):
            return
    clients, comparator, comparator_path = prepare_seed(dataset, seed, x, y, environment, resume)
    common = {"fingerprint": fingerprint, "dataset": dataset, "seed": seed,
              "agents": clients.num_clients, "dimension": clients.num_features,
              "graph": config["graph"], "configured_gamma": config["gamma"],
              "gamma_applies_to": ["deco_exp", "deco_kt", "uncompressed", "dc_dogd", "choco_sgd"],
              "compressed_baseline_radius": config["baseline_radius"], "comparator_sha256": sha256(comparator_path)}
    for label in config["reference_methods"]:
        summary, trace = evaluate(clients, comparator, label, seed, config)
        path = base / f"s{seed:02d}_{label}"
        np.savez_compressed(path.with_suffix(".npz"), **trace)
        write_json(path.with_suffix(".json"), {**summary, **common})
    runs, traces = [], {}
    for method in config["methods"]:
        for index, eta in enumerate(environment["eta_grid"]):
            summary, trace = evaluate(clients, comparator, method, seed, config, eta)
            runs.append({**summary, "eta_index": index})
            traces.update({f"{method}_eta{index:02d}__{key}": value for key, value in trace.items()})
    sweep_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(sweep_path.with_suffix(".npz"), **traces)
    write_json(sweep_path.with_suffix(".json"), {**common, "runs": runs})
    print(f"{dataset}/s{seed:02d}: {len(runs)} rate runs and {len(config['reference_methods'])} references", flush=True)


def select_dataset(dataset, environment):
    config = environment["config"]
    blocks = [json.loads((OUTPUT / "sweep" / dataset / f"s{seed:02d}.json").read_text())
              for seed in range(config["seed_count"])]
    assert all(block["fingerprint"] == environment["fingerprint"] for block in blocks)
    selection = {"fingerprint": environment["fingerprint"], "criterion": config["selection"],
                 "eta_grid": environment["eta_grid"], "selected": {}, "selected_index": {}, "scores": {}}
    for method in config["methods"]:
        losses = np.array([[next(run["cumulative_network_loss"] for run in block["runs"]
                                if run["label"] == method and run["eta_index"] == index)
                            for index in range(len(environment["eta_grid"]))] for block in blocks], dtype=float)
        assert np.isfinite(losses).all(), "Post-hoc selection requires finite sweep losses."
        means = losses.mean(0)
        selected = int(np.argmin(means))
        selection["selected"][method] = environment["eta_grid"][selected]
        selection["selected_index"][method] = selected
        selection["scores"][method] = means.tolist()
        for seed, block in enumerate(blocks):
            run = next(row for row in block["runs"] if row["label"] == method and row["eta_index"] == selected)
            summary = {**{key: value for key, value in block.items() if key != "runs"}, **run,
                       "selection": "post-hoc mean-loss minimum", "selected_eta_index": selected}
            path = OUTPUT / "real" / dataset / f"s{seed:02d}_{method}"
            with np.load(OUTPUT / "sweep" / dataset / f"s{seed:02d}.npz") as traces:
                prefix = f"{method}_eta{selected:02d}__"
                np.savez_compressed(path.with_suffix(".npz"), **{key: traces[prefix + key] for key in TRACE_FIELDS})
            write_json(path.with_suffix(".json"), summary)
    write_json(OUTPUT / "real" / dataset / "selection.json", selection)
    print(f"{dataset}: post-hoc choices {selection['selected']}", flush=True)


def statistics(environment):
    config = environment["config"]
    signs = np.array(list(itertools.product((-1, 1), repeat=config["seed_count"])))
    rows = []
    for dataset in config["datasets"]:
        selected = json.loads((OUTPUT / "real" / dataset / "selection.json").read_text())
        blocks = [json.loads((OUTPUT / "sweep" / dataset / f"s{seed:02d}.json").read_text())
                  for seed in range(config["seed_count"])]
        refs = [json.loads((OUTPUT / "real" / dataset / f"s{seed:02d}_deco_exp.json").read_text())
                for seed in range(config["seed_count"])]
        assert all(row["fingerprint"] == environment["fingerprint"] for row in [selected, *blocks, *refs])
        for method in config["methods"]:
            for index, eta in enumerate(environment["eta_grid"]):
                diffs = np.array([ref["network_regret"] - next(run["network_regret"] for run in block["runs"]
                                  if run["label"] == method and run["eta_index"] == index)
                                  for ref, block in zip(refs, blocks)])
                p = float(np.mean(np.abs((signs * diffs).mean(1)) >= abs(diffs.mean()) - 1e-12))
                rows.append({"dataset": dataset, "comparison": "deco_exp minus " + method,
                             "method": method, "eta_index": index, "eta0": eta,
                             "posthoc_selected": index == selected["selected_index"][method],
                             "n": len(diffs), "differences": diffs.tolist(),
                             "mean_difference": float(diffs.mean()), "sd_difference": float(diffs.std(ddof=1)),
                             "p_signflip_two_sided": p})
    previous = 0.0
    for rank, index in enumerate(sorted(range(len(rows)), key=lambda i: rows[i]["p_signflip_two_sided"])):
        previous = min(1.0, max(previous, (len(rows) - rank) * rows[index]["p_signflip_two_sided"]))
        rows[index]["p_holm"] = previous
    write_json(OUTPUT / "paired_statistics.json", {"fingerprint": environment["fingerprint"],
               "family_size": len(rows), "scope": config["statistical_family"],
               "null_assumption": "Independent sign symmetry for each fixed paired comparison.",
               "comparisons": rows, "selected_comparisons": [row for row in rows if row["posthoc_selected"]]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--statistics-only", action="store_true")
    parser.add_argument("--comparators-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = json.loads((ROOT / "configs/real_data.json").read_text())
    paths = sorted((ROOT / "deco_experiments").rglob("*.py"))
    paths += [Path(__file__), ROOT / "scripts/run_synthetic_experiments.py", ROOT / "configs/real_data.json", ROOT / "uv.lock"]
    paths += [ROOT / "data/libsvm" / dataset for dataset in config["datasets"]]
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in paths}
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    environment = {"fingerprint": fingerprint, "input_sha256": hashes, "config": config,
                   "eta_grid": np.logspace(config["log10_eta_min"], config["log10_eta_max"], config["eta_count"]).tolist(),
                   "datasets": config["datasets"], "seed_count": config["seed_count"],
                   "python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__}
    if args.statistics_only:
        previous = json.loads((OUTPUT / "environment.json").read_text())
        assert previous["fingerprint"] == fingerprint
        statistics(environment)
        return
    datasets = args.dataset or config["datasets"]
    assert set(datasets).issubset(config["datasets"])
    write_json(OUTPUT / "environment.json", environment)
    for dataset in datasets:
        x, y, normalization = normalize_dataset(dataset)
        normalization["fingerprint"] = fingerprint
        write_json(OUTPUT / "real" / dataset / "normalization.json", normalization)
        for seed in range(config["seed_count"]):
            if args.comparators_only:
                _, comparator, _ = prepare_seed(dataset, seed, x, y, environment, not args.no_resume)
                print(f"{dataset}/s{seed:02d}: raw comparator norm={comparator.norm():.9g}", flush=True)
                continue
            run_seed(dataset, seed, x, y, environment, not args.no_resume)
        if args.comparators_only:
            continue
        select_dataset(dataset, environment)
    if not args.dataset and not args.comparators_only:
        statistics(environment)


if __name__ == "__main__":
    main()
