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


def sizes() -> None:
    data = load("performance")
    names = {"avx512": ("AVX-512", BLUE), "avx512-nt": ("AVX-512, streaming stores", ORANGE), "auto": ("compiler-vectorized", AQUA), "fused": ("scalar", YELLOW)}
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    for kernel, (label, color) in names.items():
        rows = sorted((r for r in data["ladder"] if r["kernel"] == kernel and r["precision"] == "double" and r["threads"] == 1), key=lambda r: r["nx"])
        if rows:
            ax.plot([r["nx"] for r in rows], [r["mlups"] for r in rows], color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", markeredgewidth=1.5, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(data["sizes"])
    ax.set_xticklabels([str(n) for n in data["sizes"]])
    ax.set_ylim(0, None)
    ax.set_title("Speed against grid size, one thread, double precision", loc="left", color=INK, fontsize=11, pad=10)
    ax.set_xlabel("grid points per side")
    ax.set_ylabel("million node updates per second")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    legend = ax.legend(loc="upper right", frameon=False, fontsize=9)
    plt.setp(legend.get_texts(), color=INK)
    fig.savefig(FIGURES / "sizes.png")
    plt.close(fig)


def cavity() -> None:
    from pylbm import fields, validate

    data = load("validation")
    row = data["cavity"][1]
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    path = ROOT / "artifacts" / f"cavity{row['cells_across'] + 2}.field"
    if path.exists():
        y, u = validate.cavity_centreline(fields.read_field(path), 0.1)
        ax.plot(u, y, color=BLUE, linewidth=2, label=f"this solver, {row['cells_across']} cells across")
    else:      # the field is not kept in the repository: fall back to the points saved with the results
        ax.plot(row["ours"], row["y"], color=BLUE, linewidth=2, label=f"this solver, {row['cells_across']} cells across")
    ax.plot(validate.GHIA_RE100_U, validate.GHIA_RE100_Y, linestyle="none", marker="o", markersize=7, markerfacecolor="white",
            markeredgecolor=ORANGE, markeredgewidth=1.8, label="Ghia, Ghia and Shin (1982)")
    ax.set_title("Lid-driven cavity, Reynolds number 100", loc="left", color=INK, fontsize=11, pad=10)
    ax.set_xlabel("horizontal velocity on the vertical centre line, as a fraction of the lid speed")
    ax.set_ylabel("height, as a fraction of the box")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    legend = ax.legend(loc="lower right", frameon=False, fontsize=9)
    plt.setp(legend.get_texts(), color=INK)
    fig.savefig(FIGURES / "cavity_profile.png")
    plt.close(fig)


def convergence() -> None:
    rows = [r for r in load("validation")["taylor_green"] if r["viscosity"] == 0.02]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for precision, color, label in (("double", BLUE, "double precision"), ("float", ORANGE, "single precision")):
        mine = sorted((r for r in rows if r["precision"] == precision), key=lambda r: r["n"])
        ax.plot([r["n"] for r in mine], [abs(r["relative_error"]) for r in mine], color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([32, 64, 128, 256])
    ax.set_xticklabels(["32", "64", "128", "256"])
    ax.set_title("Error in the decay rate of a vortex array (viscosity 0.02)", loc="left", color=INK, fontsize=11, pad=10)
    ax.set_xlabel("grid points per side")
    ax.set_ylabel("relative error of the measured viscosity")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    legend = ax.legend(loc="center left", frameon=False, fontsize=9)
    plt.setp(legend.get_texts(), color=INK)
    fig.savefig(FIGURES / "convergence.png")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    ladder()
    sizes()
    cavity()
    convergence()
    print("wrote", ", ".join(sorted(p.name for p in FIGURES.glob("*.png"))))
