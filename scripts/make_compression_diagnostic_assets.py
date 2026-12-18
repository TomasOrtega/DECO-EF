"""Build the three-panel quantization and topology figure from the diagnostic runs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_style import (
    IEEE_BLUE, IEEE_GRAY, IEEE_GREEN, IEEE_PURPLE, apply_paper_style, marker_positions, style_axis,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/compression_diagnostic"
FIGURE = ROOT / "figures/compression_diagnostic"
LABELS = [*(f"complete_b{bits}" for bits in range(3, 7)),
          "complete_identity", "ring_b3", "grid_b3"]
FIELDS = ("round", "network_regret", "cumulative_network_loss",
          "cumulative_comparator_loss", "transmitted_bits", "disagreement")


def load_diagnostic():
    environment = json.loads((RESULTS / "environment.json").read_text())
    for source, digest in environment["input_sha256"].items():
        assert hashlib.sha256((ROOT / source).read_bytes()).hexdigest() == digest, source
    traces = {}
    for label in LABELS:
        seeds = []
        for seed in range(100):
            path = RESULTS / "runs" / f"s{seed:03d}_{label}"
            run = json.loads(path.with_suffix(".json").read_text())
            assert run["fingerprint"] == environment["fingerprint"]
            assert run["seed"] == seed
            with np.load(path.with_suffix(".npz")) as trace:
                assert np.array_equal(trace["round"], np.arange(1, 3001))
                assert all(np.isfinite(trace[key]).all() for key in trace.files)
                for key in ("network_regret", "transmitted_bits"):
                    assert trace[key][-1] == run[key]
                np.testing.assert_allclose(
                    trace["network_regret"],
                    trace["cumulative_network_loss"] - trace["cumulative_comparator_loss"],
                    rtol=1e-12, atol=1e-10,
                )
                seeds.append({key: trace[key].copy() for key in FIELDS})
        traces[label] = {key: np.stack([seed[key] for seed in seeds]) for key in FIELDS}
    exact = traces["complete_identity"]
    for label, trace in traces.items():
        np.testing.assert_array_equal(trace["cumulative_comparator_loss"], exact["cumulative_comparator_loss"])
        bits = 32 * 20 if label == "complete_identity" else 32 + 20 * int(label[-1])
        np.testing.assert_array_equal(
            trace["transmitted_bits"], np.broadcast_to(20 * bits * np.arange(1, 3001), (100, 3000)),
        )
    return traces


def make_compression_diagnostic_figure():
    traces = load_diagnostic()
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.8), layout="constrained")
    quantized = [traces[f"complete_b{bits}"] for bits in range(3, 7)]
    payloads = np.array([trace["transmitted_bits"][0, -1] / 1e6 for trace in quantized])
    differences = np.stack([
        trace["network_regret"][:, -1] - traces["complete_identity"]["network_regret"][:, -1]
        for trace in quantized
    ])
    cumulative = np.stack([trace["disagreement"].sum(axis=1) for trace in quantized])
    for ax, values, color, marker in zip(axes[:2], (differences, cumulative),
                                       (IEEE_BLUE, IEEE_PURPLE), ("o", "s")):
        mean, sd = values.mean(axis=1), values.std(axis=1, ddof=1)
        ax.errorbar(payloads, mean, yerr=sd, color=color, marker=marker,
                    linewidth=.9, markersize=3.8, capsize=2, elinewidth=.7,
                    label=r"mean $\pm$ std.")
        for x, y, bits in zip(payloads, mean, range(3, 7)):
            ax.annotate(f"b={bits}", (x, y), textcoords="offset points", xytext=(3, 3), fontsize=7)
        ax.set_xlabel("broadcast payload (Mbit)")
    axes[0].set_ylabel(r"final regret gap $R_b-R_{\mathrm{exact}}$")
    axes[0].axhline(0, color=IEEE_GRAY, linewidth=.45, alpha=.7)
    axes[0].legend(frameon=False, loc="best", handlelength=1.6)
    axes[1].set_ylabel("cumulative disagreement")

    rounds = np.arange(1, 3001)
    styles = (("ring_b3", "ring", IEEE_BLUE, "-", "o"),
              ("grid_b3", "grid", IEEE_GREEN, "--", "s"),
              ("complete_b3", "complete", IEEE_GRAY, ":", "^"))
    positive_bands = True
    for key, label, color, line, marker in styles:
        values = traces[key]["disagreement"]
        mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
        positive_bands &= bool(np.all(mean[1:] - sd[1:] > 0))
        axes[2].plot(rounds, mean, color=color, linestyle=line, marker=marker,
                     markevery=marker_positions(rounds, count=10), markersize=3.2,
                     markeredgewidth=.55, markerfacecolor="white", linewidth=.95, label=label)
        axes[2].fill_between(rounds, mean - sd, mean + sd, color=color, alpha=.13, linewidth=0)
    if positive_bands:
        axes[2].set_yscale("log")
    else:
        axes[2].set_yscale("symlog", linthresh=1e-5)
    axes[2].set(xlabel="round", ylabel="prediction disagreement")
    axes[2].legend(frameon=False, loc="best", handlelength=1.8)
    for ax, title in zip(axes, ("(a) Regret difference", "(b) Consensus cost", "(c) Topology effect")):
        ax.set_title(title, loc="left", fontsize=10)
        style_axis(ax)
    fig.align_ylabels(axes)
    fig.savefig(FIGURE.with_suffix(".pdf"))
    fig.savefig(FIGURE.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"Verified 700 diagnostic runs; topology scale: {'log' if positive_bands else 'symlog'}")


if __name__ == "__main__":
    apply_paper_style()
    make_compression_diagnostic_figure()
