"""Shared colors, labels, and Matplotlib style for the paper figures."""
from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt


IEEE_BLUE = "#0072B2"
IEEE_ORANGE = "#D55E00"
IEEE_GREEN = "#009E73"
IEEE_PURPLE = "#6F4E7C"
IEEE_GRAY = "#4D4D4D"
DATASET_LABELS = {
    "cadata": "cadata",
    "cpusmall": "cpusmall",
    "space_ga": "space ga",
    "abalone": "abalone",
}


def apply_paper_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "font.size": 8.8,
        "axes.titlesize": 9.2,
        "axes.labelsize": 9.0,
        "legend.fontsize": 7.4,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.linewidth": 0.6,
        "axes.unicode_minus": False,
        "lines.linewidth": 1.05,
        "lines.markersize": 3.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.015,
    })


def marker_positions(xs: list[Any], count: int) -> list[int]:
    if len(xs) <= count:
        return list(range(len(xs)))
    if count <= 1:
        return [0]
    return sorted({round(index * (len(xs) - 1) / (count - 1)) for index in range(count)})


def style_axis(ax, axis: str = "both") -> None:
    ax.minorticks_on()
    ax.grid(True, which="major", axis=axis, linewidth=0.32, alpha=0.48)
    ax.grid(True, which="minor", axis=axis, linewidth=0.18, alpha=0.28)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3, width=0.6)
