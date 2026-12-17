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


def decisions_figure(doc):
    """Display whole-key variation and all recorded decision states with exact counts."""
    from .decision_tables import CONDITIONS, LABELS, STATES

    fig = plt.figure(figsize=(WIDTH_MM / 25.4, 128 / 25.4), layout="constrained")
    slots = fig.add_gridspec(3, 2, height_ratios=(1.0, 0.13, 1.48), width_ratios=(1.0, 1.0))
    selections = doc["selection"]
    selected = doc["profile"]
    chart = fig.add_subplot(slots[0, 0])
    chart.set_title("a   Benign edits accepted", loc="left")
    hist = fig.add_subplot(slots[0, 1], sharey=chart)
    hist.set_title("b   Keys by number of affected sources", loc="left")
    chart.set(
        ylim=(3.54, -0.53),
        yticks=range(4),
        yticklabels=list(LABELS.values()),
        xlim=(-1.0, 49.0),
        xticks=(0, 9, 18, 27, 36),
    )
    chart.spines["bottom"].set_bounds(0, 36)
    chart.grid(axis="x", color=GRID, linewidth=0.55)
    chart.set_xlabel("Accepted edits per key (out of 36)")
    chart.get_yticklabels()[list(LABELS).index(selected)].set_weight("bold")
    hist.set(
        xlim=(-0.5, 6.5), xticks=[0, 1, 2, 3, 4, 5.65], xticklabels=["0", "1", "2", "3", "4", "Total"]
    )
    hist.tick_params(labelleft=False, bottom=False)
    hist.set_xlabel("Sources with an accepted Reprompt per key")
    hist.axvline(4.74, color=GRID, lw=0.5)
    for y, k in enumerate(LABELS):
        block = selections[k]["blocks"]
        good = np.array([v["edits_W"] for v in block])
        bad = np.array([v["accepted_sources"] for v in block])
        if len(block) != 16 or np.any((good < 0) | (good > 36) | (bad < 0) | (bad > 4)):
            raise ValueError("Invalid per-key counts")
        highlight = k == selected
        if highlight:
            for axis in (chart, hist):
                axis.axhspan(y - 0.43, y + 0.43, color="#E8F2F8", lw=0, zorder=0)
        for value, count in zip(*np.unique(good, return_counts=True), strict=True):
            offsets = np.arange(count) - (count - 1) / 2
            gap = min(0.14, 0.55 / max(1, count - 1))
            chart.scatter(
                np.full(count, value),
                y + offsets * gap,
                s=8,
                edgecolor="#576E7E",
                facecolor="white",
                lw=0.55,
                clip_on=False,
                zorder=2,
            )
        chart.scatter(
            good.mean(),
            y,
            marker="D" if highlight else "s",
            s=27,
            ec=INK,
            lw=0.45,
            color=BLUE if highlight else "#465E70",
            clip_on=False,
            zorder=3,
        )
        weight = "bold" if highlight else "normal"
        chart.text(38, y, f"{good.sum()}/576", fontsize=7.25, va="center", fontweight=weight)
        for x, count in enumerate(np.bincount(bad, minlength=5)):
            hist.text(
                x,
                y,
                str(count),
                ha="center",
                va="center",
                color=INK if count else "#6A7883",
                fontweight=weight,
                fontsize=7.5,
            )
        hist.text(5.65, y, f"{bad.sum()}/64", ha="center", va="center", fontsize=7.5, fontweight=weight)
        hist.axhline(y + 0.5, color=GRID, lw=0.5)
    guide = fig.add_subplot(slots[1, :])
    guide.set_axis_off()
    keys = [
        Line2D(
            [],
            [],
            marker="o",
            ms=3.5,
            ls="",
            markeredgewidth=0.6,
            mec="#576E7E",
            mfc="white",
            label="Individual key",
        ),
        Line2D(
            [],
            [],
            marker="s",
            ms=5,
            ls="",
            markeredgewidth=0.4,
            mec=INK,
            mfc="#465E70",
            label="Overall",
        ),
        Line2D(
            [],
            [],
            marker="D",
            ms=5,
            ls="",
            markeredgewidth=0.4,
            mec=INK,
            mfc=BLUE,
            label="Selected operating point",
        ),
    ]
    guide.legend(
        handles=keys, loc="center", ncol=3, frameon=False, columnspacing=1.25, handletextpad=0.55
    )
    area = slots[2, :].subgridspec(1, 2, width_ratios=(1.14, 1.0))
    chart = fig.add_subplot(area[0])
    chart.set_title("c   Held-out decisions", loc="left")
    chart.set(
        ylim=(5.64, -1.0),
        yticks=range(6),
        yticklabels=list(CONDITIONS.values()),
        xticks=(0, 25, 50, 75, 100),
        xlim=(0, 100),
    )
    chart.set_xlabel("Share of queries (%)")
    chart.grid(axis="x", linewidth=0.55, color=GRID)
    colors = (BLUE, ORANGE, "#8965A0", "#607381")
    hatch = ("", "////", "xxx", "...")
    table = fig.add_subplot(area[1], sharey=chart)
    table.set_axis_off()
    table.set_xlim(-0.65, 4.6)
    table.set_title("Counts", loc="left")
    names = ("Total", "W", "F", "U", "N")
    for j, k in enumerate(names):
        table.text(j, -0.73, k, fontsize=7.25, weight="bold", ha="center", va="center")
    table.axhline(-0.4, color=INK, lw=0.65)
    for y, k in enumerate(CONDITIONS):
        obs = doc["holdout"][k]
        left = 0.0
        for letter, clr, texture in zip(STATES, colors, hatch, strict=True):
            width = 100.0 * obs[letter] / obs["n"]
            if width:
                chart.barh(
                    y,
                    width,
                    left=left,
                    height=0.62,
                    color=clr,
                    edgecolor="white",
                    lw=0.25,
                    hatch=texture,
                )
            left += width
        if abs(left - 100.0) > 1e-8:
            raise ValueError("Verdict counts do not sum to 100%")
        for j, key in enumerate(("n", *STATES)):
            table.text(j, y, str(obs[key]), fontsize=7.5, ha="center", va="center")
        table.axhline(y + 0.5, color=GRID, lw=0.5)
    from matplotlib.patches import Patch

    labels = ("W  Accepted", "F  Strong mismatch", "U  Unverified", "N  No sign")
    handles = [
        Patch(facecolor=c, edgecolor="white", hatch=h, label=text)
        for c, h, text in zip(colors, hatch, labels, strict=True)
    ]
    fig.legend(
        handles=handles,
        ncol=4,
        frameon=False,
        loc="outside lower center",
        handlelength=1.9,
        columnspacing=1.35,
        handletextpad=0.5,
    )
    return fig


def outputs():
    result = {"coverage": (coverage_figure, DATA / "synthetic.json")}
    sheet = ROOT / "figures" / "decisions.json"
    if sheet.is_file():
        result["decisions"] = (decisions_figure, sheet)
    return result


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
