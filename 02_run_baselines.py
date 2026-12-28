#!/usr/bin/env python3
"""Step 2: score the classical (non-ML) methods and the reference cases.

    python 02_run_baselines.py                       # default layouts
    python 02_run_baselines.py --layouts harbours random:10:0

Writes outputs/references.json, outputs/<layout>/baselines.json and
outputs/figures/gauge_layouts.png. The simple methods take seconds, the grid solver
(tidepinn/inverse.py) about half a minute per layout; its solution is kept in
outputs/<layout>/solver.npz for the later steps.
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tidepinn import coast, data, experiment
from tidepinn.geometry import Domain, gauge_layout

DEFAULT_LAYOUTS = ["harbours", "random:10:0", "random:25:0", "random:25:1", "random:25:2", "random:50:0"]


def layout_figure(td, specs, path):
    """Map of every gauge layout, titled with how far the worst-covered sea cell
    is from its nearest gauge (large = the methods must extrapolate)."""
    domain = Domain.from_data(td)
    lat, lon = td.cell_latlon()
    x, y = domain.metric_km(lat, lon)
    ncol = min(3, len(specs))
    nrow = int(np.ceil(len(specs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 5.2 * nrow), constrained_layout=True, squeeze=False)
    for ax in axes.flat[len(specs):]:
        ax.axis("off")
    for ax, spec in zip(axes.flat, specs):
        g, _ = gauge_layout(td, spec)
        far = np.hypot(x[:, None] - x[g][None], y[:, None] - y[g][None]).min(axis=1).max()
        if not coast.outlines():
            ax.pcolormesh(td.lon, td.lat, np.where(td.ocean, np.nan, 1.0), cmap="Greys", vmin=0, vmax=1.5, shading="auto")
        coast.draw(ax, td.lon, td.lat, land="#c8c2b4")
        ax.plot(lon[g], lat[g], "^", color="#d62728", mec="k", ms=7, zorder=3)
        ax.set_title(f"{spec}: {len(g)} gauges\nfarthest sea cell {far:.0f} km from a gauge", fontsize=10)
        ax.set_aspect(1 / np.cos(np.deg2rad(td.lat.mean())))
    fig.suptitle("Gauge layouts ('harbours' = realistic island harbours; random = statistical test)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layouts", nargs="+", default=DEFAULT_LAYOUTS)
    ap.add_argument("--split", default=experiment.DEFAULT_SPLIT)
    args = ap.parse_args()

    td = data.load()
    layout_figure(td, args.layouts, experiment.OUT_DIR / "figures" / "gauge_layouts.png")
    refs = experiment.reference_scores(td, args.split)
    experiment.save_json(refs, experiment.OUT_DIR / "references.json")
    for name, m in refs.items():
        print(f"{name:58s} vector RMSE {m['vector_rmse_ms']:.3f} m/s")

    for spec in args.layouts:
        res = {name: experiment.score(td, coefs, spec, args.split)
               for name, coefs in experiment.baseline_coefs(td, spec, args.split).items()}
        solver = experiment.solver_coefs(td, spec, args.split, experiment.solver_cache(spec))
        res[experiment.SOLVER] = experiment.score(td, solver, spec, args.split)
        experiment.save_json(res, experiment.OUT_DIR / experiment.layout_tag(spec) / "baselines.json")
        for name, m in res.items():
            print(f"{spec:12s} {name:40s} h {m['h_rmse_ungauged_m']:.3f} m   "
                  f"currents {m['vector_rmse_ms']:.3f} m/s ({m['relative_vector_error']:.2f})")


if __name__ == "__main__":
    main()
