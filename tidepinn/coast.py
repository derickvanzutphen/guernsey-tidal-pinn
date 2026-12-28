"""The real coastline, for drawing maps only.

The ocean model knows land as 1.5 km squares. That is right for the physics and
the scoring, but it makes the islands look like blocks, so maps draw the true
coast on top. The outlines come from tools/fetch_coastline.py; a region without
a coastline file simply keeps the blocky land.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import region

LAND = "#e9d8a6"
SHORE = "#4a4231"


def path() -> Path:
    return region.REGION_FILE.parent / "coast" / region.REGION_FILE.name


def outlines() -> list[np.ndarray]:
    """Closed land outlines as (n, 2) arrays of lon, lat (empty if not downloaded)."""
    f = path()
    return [np.array(r) for r in json.loads(f.read_text())["land"]] if f.exists() else []


def fill_land(grid: np.ndarray) -> np.ndarray:
    """Copy sea values into NaN (land) cells from their neighbours, layer by layer, so
    colours run right up to the true coast. For drawing only."""
    g = np.array(grid, dtype=float)
    while np.isnan(g).any() and not np.isnan(g).all():
        p = np.pad(g, 1, constant_values=np.nan)
        near = np.stack([p[1 + a:p.shape[0] - 1 + a, 1 + b:p.shape[1] - 1 + b]
                         for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b])
        ok = ~np.isnan(near)
        mean = np.where(ok, near, 0).sum(0) / np.maximum(ok.sum(0), 1)
        new = np.isnan(g) & ok.any(0)
        g[new] = mean[new]
    return g


def draw(ax, lon, lat, land=LAND, shore=SHORE, lw=0.6, zorder=2) -> None:
    """Draw the land on a matplotlib map and pin the view to the data's own cells."""
    for r in outlines():
        ax.fill(r[:, 0], r[:, 1], facecolor=land, edgecolor=shore, lw=lw, zorder=zorder)
    dx, dy = (lon[1] - lon[0]) / 2, (lat[1] - lat[0]) / 2
    ax.set_xlim(lon[0] - dx, lon[-1] + dx)
    ax.set_ylim(lat[0] - dy, lat[-1] + dy)
