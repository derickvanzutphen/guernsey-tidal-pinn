#!/usr/bin/env python3
"""Step 1: read the Copernicus AMM15 files, check them, save a compact copy.

    python 01_prepare_data.py

Writes data/processed_amm15_2025.npz and outputs/figures/01_data_overview.png.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tidepinn import data, harmonics
from tidepinn.constants import CURRENT_SITES, HARBOUR_GAUGES
from tidepinn.region import REGION


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=REGION["data_dir"], help="default: the region file's data_dir")
    ap.add_argument("--fig-dir", default=str(Path(REGION["out_dir"]) / "figures"))
    args = ap.parse_args()

    td = data.load_netcdf(args.data_dir)
    out = Path(args.data_dir) / data.PROCESSED_NAME
    data.save(td, out)

    speed = np.hypot(td.u, td.v)
    print(f"grid {td.ocean.shape[0]} x {td.ocean.shape[1]} "
          f"({td.lat[0]:.2f}-{td.lat[-1]:.2f}N, {td.lon[0]:.2f}-{td.lon[-1]:.2f}E), "
          f"{td.n_ocean} ocean cells, {td.t_hours.size} hours from {td.t0}")
    print(f"sea level  {td.h.min():+.2f} .. {td.h.max():+.2f} m")
    print(f"speed      mean {speed.mean():.2f} m/s, max {speed.max():.2f} m/s")
    print(f"depth      {td.depth[td.ocean].min():.1f} .. {td.depth[td.ocean].max():.1f} m")
    print(f"saved {out}")

    # --- overview figure: bathymetry, M2 tide, peak current speed ---
    Path(args.fig_dir).mkdir(parents=True, exist_ok=True)
    om = harmonics.omegas_rad_per_hour(["M2"])
    amp, _ = harmonics.amplitude_phase(harmonics.fit(td.t_hours, td.h, om))

    def to_grid(vals):
        g = np.full(td.ocean.shape, np.nan)
        g[td.rows, td.cols] = vals
        return g

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), constrained_layout=True)
    panels = [
        (np.where(td.ocean, td.depth, np.nan), "Water depth (m)", "viridis_r"),
        (to_grid(amp[0]), "M2 tide amplitude (m)", "plasma"),
        (to_grid(np.percentile(speed, 99, axis=0)), "Peak current speed, 99th pct (m/s)", "magma"),
    ]
    for ax, (grid, title, cmap) in zip(axes, panels):
        pcm = ax.pcolormesh(td.lon, td.lat, grid, cmap=cmap, shading="auto")
        ax.set_facecolor("#c8c2b4")
        fig.colorbar(pcm, ax=ax, shrink=0.85)
        ax.set_title(title)
        ax.set_aspect(1 / np.cos(np.deg2rad(td.lat.mean())))
    for name, (la, lo) in HARBOUR_GAUGES.items():
        axes[0].plot(lo, la, "w^", ms=7, mec="k")
    for name, (la, lo) in CURRENT_SITES.items():
        axes[2].plot(lo, la, "co", ms=5, mec="k")
        axes[2].annotate(name, (lo, la), xytext=(4, 4), textcoords="offset points", color="w", fontsize=8)
    axes[0].set_xlabel("triangles: virtual harbour tide gauges")
    fig.suptitle("Copernicus AMM15 (1.5 km), 2025: the 'truth' this project learns to reconstruct")
    fig.savefig(Path(args.fig_dir) / "01_data_overview.png", dpi=130)
    print(f"saved {Path(args.fig_dir) / '01_data_overview.png'}")


if __name__ == "__main__":
    main()
