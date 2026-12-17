"""Research figures from archived numeric evidence. No access to model weights or images."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("SOURCE_DATE_EPOCH", "1797379200")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evidence"
WIDTH_MM = 178
BLUE = "#0072B2"
ORANGE = "#D55E00"
INK = "#202B35"
GRID = "#D8DFE5"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.titlepad": 7,
    "axes.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.spines.left": False,
    "axes.edgecolor": "#53606C",
    "axes.linewidth": 0.65,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "ytick.major.size": 0,
    "xtick.major.size": 2,
    "xtick.major.width": 0.6,
    "axes.grid": False,
    "axes.axisbelow": True,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "figure.constrained_layout.w_pad": 0.055,
    "figure.constrained_layout.h_pad": 0.055,
}


def read(path):
    return json.loads(path.read_bytes())


def coverage_figure(doc):
    """Score availability and coverage conditional on correct blind decoding."""
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, 84 / 25.4), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=(0.94, 1, 1), height_ratios=(1, 0.115))
    axes = [fig.add_subplot(grid[0, j]) for j in range(3)]
    legend = fig.add_subplot(grid[1, :])
    legend.set_axis_off()
    levels = sorted(doc["levels"])
    rows = doc["results"]
    for ax in axes:
        ax.grid(axis="y", color=GRID, linewidth=0.55)
    ax = axes[0]
    availability = []
    for level in levels:
        cells = [r for r in rows if r["signal"] == level]
        n = sum(r["trials"] for r in cells)
        scored = sum(r["coverage"]["pooled"]["n"] for r in cells)
        if n != 2 * doc["keys"] * doc["per_key"]:
            raise ValueError("Missing simulation rows")
        availability.append(100.0 * scored / n)
    bars = ax.bar(range(len(levels)), availability, color="#586C7B", width=0.65)
    for i, res in enumerate(availability):
        if res == 0:
            ax.plot(i, 0, marker="|", ms=5, color=INK, clip_on=False)
    ax.bar_label(
        bars,
        labels=[f"{v:g}" if v in (0.0, 100.0) else f"{v:.1f}" for v in availability],
        padding=2,
        fontsize=7,
    )
    ax.set(
        xticks=range(len(levels)),
        xticklabels=[f"{v:.2f}" for v in levels],
        yticks=[0, 25, 50, 75, 100],
        ylim=(0, 112),
        xlim=(-0.60, len(levels) - 0.4),
    )
    ax.set_title("a   Blind readout", loc="left")
    ax.set_ylabel("Correct index and score (%)")
    ax.set_xlabel("Signal coefficient\n8,192 trials per level")
    for col, case in enumerate(("similar", "boundary"), 1):
        ax = axes[col]
        tag = "b" if col == 1 else "c"
        truth = next(v["truth"]["pooled"] for v in rows if v["case"] == case)
        ax.set_title(f"{tag}   Cosine {truth:.4f}", loc="left")
        ax.axhline(95, color=INK, linestyle=(0, (3.0, 2.0)), linewidth=0.8, zorder=1)
        labels = []
        for level in levels:
            nums = [v["coverage"]["pooled"] for v in rows if v["case"] == case and v["signal"] == level]
            denom = sum(v["n"] for v in nums)
            if not denom:
                continue
            x = len(labels)
            labels.append(f"{level:.2f}\n({denom:,})")
            for k, dx, shape, color in (("before", -0.17, "s", ORANGE), ("after", 0.17, "D", BLUE)):
                values = [100 * v[k] / v["n"] for v in nums if v["n"]]
                pooled = sum(v[k] for v in nums) * 100 / denom
                jitter = np.linspace(-0.086, 0.086, len(values))
                ax.scatter(
                    x + dx + jitter,
                    values,
                    s=9,
                    facecolor="white",
                    edgecolor=color,
                    marker="o",
                    linewidth=0.6,
                    zorder=2,
                )
                ax.scatter(
                    x + dx,
                    pooled,
                    s=24,
                    color=color,
                    marker=shape,
                    edgecolor=INK,
                    linewidth=0.4,
                    zorder=3,
                )
                if min(values) < 70:
                    raise ValueError("Revisit coverage limits for these data")
        ax.set(
            xticks=range(len(labels)),
            xticklabels=labels,
            yticks=[70, 80, 90, 95, 100],
            xlim=(-0.54, len(labels) - 0.46),
            ylim=(70, 102),
        )
        ax.set_xlabel("Signal coefficient (scored trials)")
        if col == 1:
            ax.set_ylabel("Interval coverage (%)")
    markers = [
        Line2D(
            [],
            [],
            marker=m,
            markeredgewidth=0.45,
            markeredgecolor=INK,
            ls="",
            ms=5,
            markerfacecolor=c,
            label=lab,
        )
        for m, c, lab in (("s", ORANGE, "Fixed-gain SE"), ("D", BLUE, "Shared-gain SE"))
    ]
    markers.extend(
        [
            Line2D(
                [], [], marker="o", ms=3, ls="", mfc="white", mec=INK, mew=0.6, label="Individual key"
            ),
            Line2D([], [], color=INK, ls=(0, (3, 2)), lw=0.8, label="Nominal 95%"),
        ]
    )
    legend.legend(
        handles=markers, loc="center", ncol=4, frameon=False, columnspacing=1.45, handletextpad=0.45
    )
    return fig


def outputs():
    return {"coverage": (coverage_figure, DATA / "synthetic.json")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "figures")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context(STYLE):
        for name, (draw, path) in outputs().items():
            fig = draw(read(path))
            for fmt in ("png", "pdf"):
                fig.savefig(args.out / f"{name}.{fmt}", dpi=600, bbox_inches=None, transparent=False)
            plt.close(fig)


if __name__ == "__main__":
    main()
