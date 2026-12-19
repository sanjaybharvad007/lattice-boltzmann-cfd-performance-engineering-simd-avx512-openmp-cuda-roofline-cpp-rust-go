"""Draw the charts in results/figures from the JSON files in results/. (The two flow pictures there are
written by the Rust field tool during the validation experiment.)"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def ladder() -> None:
    data = load("performance")
    largest = data["sizes"][-1]
    rows = {(r["kernel"], r["precision"], r["threads"]): r for r in data["ladder"] if r["nx"] == largest}
    steps = [("legacy", "double", 1, "plain C as first written"), ("two-pass", "double", 1, "arrays per direction, no branches"),
             ("fused", "double", 1, "one pass instead of two"), ("auto-generic", "double", 1, "compiler vectorization, generic source"),
             ("auto", "double", 1, "compiler vectorization, rewritten loop"), ("avx512", "double", 1, "AVX-512 intrinsics"),
             ("avx512-nt", "double", 1, "streaming stores"), ("avx512-nt", "double", 2, "two threads"),
             ("avx512", "float", 2, "single precision, two threads")]
    steps = [s for s in steps if s[:3] in rows]
    values = [rows[s[:3]]["mlups"] for s in steps]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ys = list(range(len(steps)))[::-1]
    ax.barh(ys, values, color=BLUE, height=0.62)
    for y, s, v in zip(ys, steps, values):
        ax.text(v + max(values) * 0.012, y, f"{v:.0f}  ({rows[s[:3]]['speedup_over_legacy']:.1f}x)", va="center", color=INK, fontsize=9)
    ax.set_yticks(ys)
    ax.set_yticklabels([s[3] for s in steps], color=INK, fontsize=9)
    ax.set_xlim(0, max(values) * 1.2)
    ax.set_title(f"The optimization ladder on a {largest} x {largest} grid (too big for the cache)", loc="left", color=INK, fontsize=11, pad=10)
    ax.set_xlabel("million node updates per second, median of 5 runs")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    fig.savefig(FIGURES / "ladder.png")
    plt.close(fig)
