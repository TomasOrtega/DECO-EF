"""Check sweep-selected rates on fresh orderings of the same data sets."""
from __future__ import annotations

import json
import math
from statistics import mean, stdev

import torch
from scipy.stats import wilcoxon

from run_real_data import (
    OUTPUT,
    clients_from_arrays,
    evaluate,
    evaluation_indices,
    normalize_dataset,
    write_json,
)


def main():
    torch.set_num_threads(1)
    environment = json.loads((OUTPUT / "environment.json").read_text())
    config = environment["config"]
    fingerprint = environment["fingerprint"]
    seeds = list(range(10_000, 10_010))
    if seeds[0] < config["seed_count"]:
        raise ValueError("Validation seeds must be distinct from the sweep seeds.")

    comparisons = []
    for dataset in config["datasets"]:
        selection = json.loads((OUTPUT / "real" / dataset / "selection.json").read_text())
        if selection["fingerprint"] != fingerprint:
            raise ValueError(f"{dataset}: selected rates do not match the saved sweep.")
        x, y, metadata = normalize_dataset(dataset)
        if metadata["dataset_sha256"] != environment["input_sha256"][f"data/libsvm/{dataset}"]:
            raise ValueError(f"{dataset}: data do not match the saved sweep.")

        # A common comparator cancels from each paired regret difference.
        comparator = x.new_zeros(x.shape[1])
        rates = {method: selection["selected"][method] for method in config["methods"]}
        gaps = {method: [] for method in rates}
        for seed in seeds:
            indices = evaluation_indices(len(y), config["agents"], seed)
            clients = clients_from_arrays(x[indices], y[indices], config["agents"])
            reference, _ = evaluate(clients, comparator, "deco_exp", seed, config)
            for method, eta0 in rates.items():
                baseline, _ = evaluate(clients, comparator, method, seed, config, eta0)
                difference = reference["cumulative_network_loss"] - baseline["cumulative_network_loss"]
                if not math.isfinite(difference):
                    raise ValueError(f"{dataset}/{method}, seed {seed}: nonfinite regret difference.")
                gaps[method].append(difference)

        for method, differences in gaps.items():
            wins = sum(difference > 0 for difference in differences)
            losses = sum(difference < 0 for difference in differences)
            # Exact two-sided Wilcoxon signed-rank test on the paired differences.
            p_value = wilcoxon(differences, alternative="two-sided", method="exact").pvalue if wins + losses else 1.0
            comparisons.append({
                "dataset": dataset,
                "method": method,
                "eta0": rates[method],
                "wins": wins,
                "losses": losses,
                "ties": len(seeds) - wins - losses,
                "mean_difference": mean(differences),
                "sd_difference": stdev(differences),
                "p_wilcoxon_two_sided": p_value,
                "differences": differences,
            })
            print(f"{dataset}/{method}: {wins}/{len(seeds)} wins, p={p_value:g}", flush=True)

    # Holm step-down correction over all data-set and method comparisons.
    previous = 0.0
    ranked = sorted(range(len(comparisons)), key=lambda i: comparisons[i]["p_wilcoxon_two_sided"])
    for rank, index in enumerate(ranked):
        previous = min(1.0, max(previous, (len(comparisons) - rank) * comparisons[index]["p_wilcoxon_two_sided"]))
        comparisons[index]["p_holm"] = previous

    write_json(OUTPUT / "fixed_rate_order_check.json", {
        "sweep_fingerprint": fingerprint,
        "seeds": seeds,
        "comparisons": comparisons,
    })


if __name__ == "__main__":
    main()
