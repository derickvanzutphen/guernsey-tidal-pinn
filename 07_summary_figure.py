#!/usr/bin/env python3
"""Step 7: one chart that summarises every gauge layout and both test periods.

    python 07_summary_figure.py

Reads outputs/<layout>/metrics.json (Oct-Dec 2025) and, if present,
outputs/<layout>/metrics_2026.json (the unseen year), and writes
outputs/figures/summary.png: current error of the simple classical method, the
grid solver, the PINN and the PINN + solver average, per layout, with "no current at all" and the harmonic-oracle
floor as reference lines.
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tidepinn import experiment

LAYOUTS = [  # (folder, label), top to bottom
    ("harbours", "5 island harbours"),
    ("random-10-s0", "10 random"),
    ("random-25-s0", "25 random (A)*"),
    ("random-25-s1", "25 random (B)"),
    ("random-25-s2", "25 random (C)"),
    ("random-50-s0", "50 random"),
]
PINN, CLASSICAL = "#257de0", "#f47230"     # categorical slots 1 and 2
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [("simple classical method", CLASSICAL, "o"), ("classical grid solver", INK2, "s"),
          ("PINN", PINN, "o"), ("PINN + grid solver, averaged", INK, "D")]    # shape and colour both differ


def best_classical(res):
    return min((v for k, v in res.items() if k.startswith("classical")), key=lambda m: m["vector_rmse_ms"])


def panel(ax, fname, title, refs):
    rows = []
    for folder, label in LAYOUTS:
        path = experiment.OUT_DIR / folder / fname
        if not path.exists():
            continue
        res = json.loads(path.read_text())
        if "PINN (physics-informed)" not in res:
            continue
        rows.append((label, best_classical(res)["vector_rmse_ms"],
                     *(res[k]["vector_rmse_ms"] for k in (experiment.SOLVER, experiment.PINN, experiment.HYBRID))))
    ys = list(range(len(rows)))[::-1]
    for y, (label, *errs) in zip(ys, rows):
        ax.plot([min(errs), max(errs)], [y, y], color="#c8c8c8", lw=2, zorder=1, solid_capstyle="round")
        # the three good methods lie close together: small vertical offsets keep them readable
        for x, dy, (_, color, marker) in zip(errs, (0.0, 0.2, 0.0, -0.2), SERIES):
            ax.scatter([x], [y + dy], s=62, color=color, marker=marker, edgecolor="white", linewidth=1.2, zorder=3)
    ax.set_yticks(ys, [r[0] for r in rows], color=INK)
    zero, oracle = refs
    for x, text, style in ((zero, "no current\nat all", "--"), (oracle, "best any tide\nmodel can do", ":")):
        if x is not None:
            ax.axvline(x, color=INK2, lw=1, ls=style, zorder=0)
            ax.text(x, len(rows) - 0.45, text, ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_title(title, color=INK, fontsize=11, pad=26)
    ax.set_xlim(0, 1.8)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("current error, RMS over every cell and hour (m/s)", color=INK2)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, length=0)


def main():
    out = experiment.OUT_DIR
    refs = json.loads((out / "references.json").read_text())
    zero = refs["no current (u = v = 0)"]["vector_rmse_ms"]
    oracle = refs["harmonic oracle (fitted to TRUE currents; upper bound)"]["vector_rmse_ms"]
    have_next = any((out / f / "metrics_2026.json").exists() for f, _ in LAYOUTS)

    fig, axes = plt.subplots(1, 2 if have_next else 1, figsize=(12 if have_next else 6.5, 4.6),
                             sharey=True, constrained_layout=True, squeeze=False)
    panel(axes[0, 0], "metrics.json", "Test period: Oct-Dec 2025", (zero, oracle))
    if have_next:
        next_refs = (None, None)
        if (out / "references_2026.json").exists():
            r = json.loads((out / "references_2026.json").read_text())
            next_refs = (r["no current (u = v = 0)"]["vector_rmse_ms"],
                         r["harmonic oracle (fitted to TRUE currents; upper bound)"]["vector_rmse_ms"])
        panel(axes[0, 1], "metrics_2026.json", "Unseen year: 2026", next_refs)
    handles = [plt.Line2D([], [], ls="", marker=m, ms=8, color=c, label=n) for n, c, m in SERIES]
    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False, fontsize=10)
    fig.supxlabel("Lower is better. Every method saw sea level at the gauges only (Jan-Sep 2025), never a "
                  "current.   *settings were tuned on layout A.", fontsize=8, color=INK2)
    path = out / "figures" / "summary.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor="white")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
