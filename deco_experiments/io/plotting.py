"""Standalone plotting and table generation from saved result files."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

from .results import aggregate_summaries, read_summaries


def plot_from_results(paths: Iterable[str | Path], output_dir: str | Path, *, kind: str = "loss_bits") -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = read_summaries(paths)
    aggregate_summaries(paths, output_dir / "aggregated_results.csv")
    if kind in {"loss_bits", "regret_bits"}:
        _plot_loss_bits(summaries, output_dir)
    elif kind == "disagreement":
        _plot_disagreement(summaries, output_dir)
    else:
        raise ValueError("kind must be 'loss_bits', 'regret_bits', or 'disagreement'")


def _plot_loss_bits(summaries: list[dict], output_dir: Path) -> None:
    if not summaries:
        return
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        _write_plot_fixture(summaries, output_dir / "loss_bits_points.csv")
        return
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    for row in summaries:
        label = _label(row)
        loss = row.get("cumulative_network_loss", row.get("network_regret", 0.0))
        ax.scatter(row.get("transmitted_bits", 0), loss, label=label)
    ax.set_xscale("symlog")
    ax.set_xlabel("transmitted bits")
    ax.set_ylabel("final cumulative network loss")
    _dedupe_legend(ax)
    fig.tight_layout()
    fig.savefig(output_dir / "loss_bits.pdf")
    fig.savefig(output_dir / "loss_bits.png", dpi=180)
    plt.close(fig)


def _plot_disagreement(summaries: list[dict], output_dir: Path) -> None:
    if not summaries:
        return
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        _write_plot_fixture(summaries, output_dir / "disagreement_points.csv")
        return
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    for row in summaries:
        ax.scatter(row.get("rounds", 0), row.get("final_disagreement", 0.0), label=_label(row))
    ax.set_xlabel("rounds")
    ax.set_ylabel("final disagreement")
    _dedupe_legend(ax)
    fig.tight_layout()
    fig.savefig(output_dir / "disagreement.pdf")
    fig.savefig(output_dir / "disagreement.png", dpi=180)
    plt.close(fig)


def _write_plot_fixture(summaries: list[dict], path: Path) -> None:
    fieldnames = sorted({key for row in summaries for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)


def _label(row: dict) -> str:
    algorithm = row.get("algorithm", {})
    compressor = row.get("compressor", {})
    method = row.get("method") or (algorithm.get("name") if isinstance(algorithm, dict) else algorithm)
    comp = compressor.get("name") if isinstance(compressor, dict) else compressor
    return f"{method}/{comp}"


def _dedupe_legend(ax) -> None:
    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    for handle, label in zip(handles, labels, strict=True):
        seen.setdefault(label, handle)
    if seen:
        ax.legend(seen.values(), seen.keys(), fontsize=7)
