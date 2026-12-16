"""Coordinates, bathymetry interpolation, gauge layouts and coastline faces.

Coordinates
-----------
The network sees normalised coordinates (xn, yn) in [-1, 1] spanning the grid.
Physical derivatives use spherical geometry with the local latitude:
    d/dx = 1 / (R cos(phi)) d/dlambda,     d/dy = 1 / R d/dphi
so  d/dx = 1 / (R cos(phi) * dlam_dxn) d/dxn  and  d/dy = 1 / (R * dphi_dyn) d/dyn.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .constants import HARBOUR_GAUGES, R_EARTH
from .data import TideData


@dataclass
class Domain:
    lon0: float; lon1: float      # grid extent, degrees
    lat0: float; lat1: float

    @classmethod
    def from_data(cls, td: TideData) -> "Domain":
        return cls(float(td.lon[0]), float(td.lon[-1]), float(td.lat[0]), float(td.lat[-1]))

    # --- normalisation ---
    def to_norm(self, lat, lon):
        xn = 2.0 * (np.asarray(lon, np.float64) - self.lon0) / (self.lon1 - self.lon0) - 1.0
        yn = 2.0 * (np.asarray(lat, np.float64) - self.lat0) / (self.lat1 - self.lat0) - 1.0
        return xn, yn

    def lat_from_yn(self, yn):
        return self.lat0 + (yn + 1.0) * 0.5 * (self.lat1 - self.lat0)

    @property
    def dlam_dxn(self) -> float:   # radians of longitude per unit xn
        return np.deg2rad(0.5 * (self.lon1 - self.lon0))

    @property
    def dphi_dyn(self) -> float:   # radians of latitude per unit yn
        return np.deg2rad(0.5 * (self.lat1 - self.lat0))

    def metric_km(self, lat, lon):
        """Local metric coordinates in km (pointwise latitude for x)."""
        lat = np.asarray(lat, np.float64); lon = np.asarray(lon, np.float64)
        x = R_EARTH * np.cos(np.deg2rad(lat)) * np.deg2rad(lon - self.lon0) / 1e3
        y = R_EARTH * np.deg2rad(lat - self.lat0) / 1e3
        return x, y


class Bathymetry:
    """Bilinear, autograd-friendly interpolation of the depth grid.

    Land cells hold depth 0, so the interpolant is only meaningful inside
    'ocean quads' (all four surrounding cells wet); collocation points are
    drawn only there."""

    def __init__(self, td: TideData, domain: Domain):
        self.depth = torch.as_tensor(td.depth, dtype=torch.float32)
        self.ny, self.nx = td.depth.shape
        self.domain = domain

    def __call__(self, xn: torch.Tensor, yn: torch.Tensor) -> torch.Tensor:
        fx = (xn + 1.0) * 0.5 * (self.nx - 1)
        fy = (yn + 1.0) * 0.5 * (self.ny - 1)
        j0 = torch.clamp(fx.detach().floor().long(), 0, self.nx - 2)
        i0 = torch.clamp(fy.detach().floor().long(), 0, self.ny - 2)
        ax = fx - j0; ay = fy - i0
        d = self.depth
        return ((1 - ax) * (1 - ay) * d[i0, j0] + ax * (1 - ay) * d[i0, j0 + 1]
                + (1 - ax) * ay * d[i0 + 1, j0] + ax * ay * d[i0 + 1, j0 + 1])


def ocean_quads(td: TideData) -> np.ndarray:
    """(M, 2) lower-left (row, col) of grid quads whose 4 corners are ocean."""
    o = td.ocean
    q = o[:-1, :-1] & o[1:, :-1] & o[:-1, 1:] & o[1:, 1:]
    return np.argwhere(q)


def sample_in_quads(quads: np.ndarray, td: TideData, n: int, rng: np.random.Generator):
    """Uniform random (xn, yn) points inside random ocean quads."""
    k = rng.integers(0, len(quads), size=n)
    r = quads[k, 0] + rng.random(n)
    c = quads[k, 1] + rng.random(n)
    ny, nx = td.ocean.shape
    xn = 2.0 * c / (nx - 1) - 1.0
    yn = 2.0 * r / (ny - 1) - 1.0
    return xn, yn


def coast_faces(td: TideData):
    """Midpoints between each ocean cell and each land neighbour, with the unit
    normal pointing from water to land. Returns (xn, yn, nx_e, ny_n) arrays.
    The edge of the box is open sea, so it is NOT treated as coast."""
    o = td.ocean
    ny, nx = o.shape
    pts = []
    for r, c in zip(td.rows, td.cols):
        for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < ny and 0 <= cc < nx and not o[rr, cc]:
                pts.append((c + 0.5 * dc, r + 0.5 * dr, dc, dr))
    a = np.array(pts, np.float64).reshape(-1, 4)
    xn = 2.0 * a[:, 0] / (nx - 1) - 1.0
    yn = 2.0 * a[:, 1] / (ny - 1) - 1.0
    return xn, yn, a[:, 2], a[:, 3]


def distance_to_land(td: TideData, max_dist: int = 50) -> np.ndarray:
    """(ny, nx) distance in grid cells from each cell to the nearest land cell
    (4-neighbour steps; 0 on land). The open edges of the box are not land."""
    land = ~td.ocean
    dist = np.where(land, 0, max_dist)
    frontier = land.copy()
    for d in range(1, max_dist):
        grown = frontier.copy()
        grown[1:, :] |= frontier[:-1, :]; grown[:-1, :] |= frontier[1:, :]
        grown[:, 1:] |= frontier[:, :-1]; grown[:, :-1] |= frontier[:, 1:]
        new = grown & ~frontier
        if not new.any():
            break
        dist[new] = d
        frontier = grown
    return dist


def nearest_ocean_cell(td: TideData, lat: float, lon: float) -> int:
    clat, clon = td.cell_latlon()
    d2 = (clat - lat) ** 2 + ((clon - lon) * np.cos(np.deg2rad(lat))) ** 2
    return int(np.argmin(d2))


def gauge_layout(td: TideData, spec: str) -> tuple[np.ndarray, list[str]]:
    """Return (ocean-cell indices, labels) for a gauge layout.

    spec = "harbours"        five virtual gauges at island harbours
         = "random:N:SEED"   N cells chosen uniformly at random
    """
    if spec == "harbours":
        idx = [nearest_ocean_cell(td, la, lo) for la, lo in HARBOUR_GAUGES.values()]
        return np.array(idx), list(HARBOUR_GAUGES)
    if spec.startswith("random:"):
        _, n, seed = spec.split(":")
        rng = np.random.default_rng(int(seed))
        idx = np.sort(rng.choice(td.n_ocean, size=int(n), replace=False))
        return idx, [f"G{i}" for i in range(len(idx))]
    raise ValueError(f"unknown gauge layout {spec!r}")
