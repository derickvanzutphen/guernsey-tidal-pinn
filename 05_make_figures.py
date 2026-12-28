#!/usr/bin/env python3
"""Step 5: figures for one gauge layout.

    python 05_make_figures.py --layout random:25:0

Writes to outputs/figures/:
  <layout>_current_maps.png   speed + arrows at peak flow: truth / classical / PINN
  <layout>_error_maps.png     where each method gets the currents wrong
  <layout>_big_russel.png     a week of currents in the Big Russel
  <layout>_training.png       loss curves
"""

import argparse
import re
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tidepinn import coast, data, experiment, harmonics
from tidepinn.constants import CURRENT_SITES
from tidepinn.region import REGION
from tidepinn.geometry import gauge_layout, nearest_ocean_cell
from tidepinn.train import load_model


def to_grid(td, vals):
    g = np.full(td.ocean.shape, np.nan)
    g[td.rows, td.cols] = vals
    return g


def sea(td, vals):
    """Like to_grid, but runs the colours up to the real coast where there is one to draw."""
    g = to_grid(td, vals)
    return coast.fill_land(g) if coast.outlines() else g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", default="random:25:0")
    ap.add_argument("--split", default=experiment.DEFAULT_SPLIT)
    args = ap.parse_args()

    td = data.load()
    tag = experiment.layout_tag(args.layout)
    fig_dir = experiment.OUT_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    om = harmonics.omegas_rad_per_hour()
    _, test = td.time_split(args.split)
    t_test = td.t_hours[test]
    gauges, _ = gauge_layout(td, args.layout)
    glat, glon = td.cell_latlon(gauges)

    res = json.loads((experiment.OUT_DIR / tag / "baselines.json").read_text())
    best = min((k for k in res if k.startswith("classical")), key=lambda k: res[k]["vector_rmse_ms"])
    methods = {"Best classical method": experiment.baseline_coefs(td, args.layout, args.split)[best]}
    model, ck = load_model(experiment.OUT_DIR / tag / "pinn.pt")
    methods["PINN"] = experiment.pinn_coefs(model, td)
    preds = {k: experiment.coef_predictions(c, t_test, om) for k, c in methods.items()}
    ut, vt = td.u[test], td.v[test]
    shading = "gouraud" if coast.outlines() else "auto"      # smooth sea only where the land is drawn on top
    aspect = 1 / np.cos(np.deg2rad(td.lat.mean()))

    # 1. maps at the moment of strongest flow in the test period
    k = int(np.argmax(np.hypot(ut, vt).mean(1)))
    when = str(np.datetime64(td.t0) + np.timedelta64(int(t_test[k]), "h"))
    panels = [("AMM15 model (truth)", ut[k], vt[k])] + [(n, p[1][k], p[2][k]) for n, p in preds.items()]
    vmax = float(np.percentile(np.hypot(ut[k], vt[k]), 99.5))
    fig, axes = plt.subplots(1, 3, figsize=(17, 6), constrained_layout=True)
    LON, LAT = np.meshgrid(td.lon, td.lat)
    s = 3
    for ax, (title, u, v) in zip(axes, panels):
        pcm = ax.pcolormesh(td.lon, td.lat, sea(td, np.hypot(u, v)), cmap="viridis",
                            vmin=0, vmax=vmax, shading=shading)
        ax.quiver(LON[::s, ::s], LAT[::s, ::s], to_grid(td, u)[::s, ::s], to_grid(td, v)[::s, ::s],
                  color="w", scale=40, width=0.003)
        ax.plot(glon, glat, "r^", ms=5, mec="k", zorder=3)
        ax.set_facecolor("#c8c2b4"); ax.set_title(title); ax.set_aspect(aspect)
        coast.draw(ax, td.lon, td.lat)
    fig.colorbar(pcm, ax=axes, shrink=0.8, label="current speed (m/s)")
    fig.suptitle(f"Depth-averaged current at {when} UTC (test period). Red triangles: {len(gauges)} tide "
                 "gauges. No method saw any current data.")
    fig.savefig(fig_dir / f"{tag}_current_maps.png", dpi=120)
    plt.close(fig)

    # 2. RMS vector error over the test period
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    for ax, (name, p) in zip(axes, preds.items()):
        err = np.sqrt(np.mean((p[1] - ut) ** 2 + (p[2] - vt) ** 2, axis=0))
        pcm = ax.pcolormesh(td.lon, td.lat, sea(td, err), cmap="magma", vmin=0, vmax=1.5, shading=shading)
        ax.plot(glon, glat, "c^", ms=5, mec="k", zorder=3)
        ax.set_facecolor("#c8c2b4"); ax.set_aspect(aspect)
        coast.draw(ax, td.lon, td.lat)
        ax.set_title(f"{name}: RMS current error (mean {err.mean():.2f} m/s)")
    fig.colorbar(pcm, ax=axes, shrink=0.8, label="m/s")
    fig.savefig(fig_dir / f"{tag}_error_maps.png", dpi=120)
    plt.close(fig)

    # 3. first test week of speed at one tidal-stream site (Channel Islands: the Big Russel)
    site = REGION.get("timeseries_site") or next(iter(CURRENT_SITES), None)
    if site is None:                                  # a region without named current sites
        site, here = "deepest cell", int(np.argmax(td.depth[td.rows, td.cols]))
    else:
        here = None
    c = here if here is not None else nearest_ocean_cell(td, *CURRENT_SITES[site])
    sl = slice(0, 24 * 7)
    days = (t_test[sl] - t_test[0]) / 24
    fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
    ax.plot(days, np.hypot(ut[sl, c], vt[sl, c]), "k", lw=2, label="AMM15 (truth)")
    for name, p in preds.items():
        ax.plot(days, np.hypot(p[1][sl, c], p[2][sl, c]), lw=1.3, label=name)
    ax.set_xlabel("days from 1 Oct 2025"); ax.set_ylabel("current speed (m/s)")
    ax.set_title(f"{site}: first test week"); ax.legend()
    fig.savefig(fig_dir / f"{tag}_{re.sub(r'[^a-z0-9]+', '_', site.lower()).strip('_')}.png", dpi=120)
    plt.close(fig)

    # 4. training curves
    h = ck["history"]
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    for key in ("data", "mass", "mom", "coast"):
        ax.semilogy(h["step"], h[key], label=key)
    ax.set_xlabel("step"); ax.set_ylabel("loss term (nondimensional)"); ax.legend()
    ax.set_title("PINN training")
    fig.savefig(fig_dir / f"{tag}_training.png", dpi=120)
    plt.close(fig)
    print(f"figures written to {fig_dir}/{tag}_*.png")


if __name__ == "__main__":
    main()
