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


def sample_groups(quads: np.ndarray, td: TideData, n_groups: int, size: int, radius: float,
                  rng: np.random.Generator):
    """(xn, yn) of n_groups * size points: each consecutive run of `size` points lies within
    +-radius grid cells of a random centre. Points that fall outside the wet quads are
    drawn again; after 20 tries they are put in the centre's own quad."""
    ny, nx = td.ocean.shape
    wet = np.zeros((ny - 1, nx - 1), bool)
    wet[quads[:, 0], quads[:, 1]] = True
    q = np.repeat(quads[rng.integers(0, len(quads), n_groups)], size, axis=0)
    centre = np.repeat(rng.random((n_groups, 2)), size, axis=0) + q
    p = np.empty_like(centre)
    todo = np.arange(len(p))
    for _ in range(20):
        p[todo] = centre[todo] + rng.uniform(-radius, radius, (len(todo), 2))
        i = np.floor(p[todo]).astype(int)
        ok = (i >= 0).all(1) & (i[:, 0] < ny - 1) & (i[:, 1] < nx - 1)
        ok[ok] = wet[i[ok, 0], i[ok, 1]]
        todo = todo[~ok]
        if not len(todo):
            break
    p[todo] = q[todo] + rng.random((len(todo), 2))
    return 2.0 * p[:, 1] / (nx - 1) - 1.0, 2.0 * p[:, 0] / (ny - 1) - 1.0


def wet_triples(td: TideData) -> np.ndarray:
    """(n, 3) ocean-cell indices of three wet cells in a row, west-east or south-north."""
    ny, nx = td.ocean.shape
    k = -np.ones((ny, nx), int)
    k[td.rows, td.cols] = np.arange(td.n_ocean)
    we = np.stack([k[:, :-2], k[:, 1:-1], k[:, 2:]], -1).reshape(-1, 3)
    sn = np.stack([k[:-2], k[1:-1], k[2:]], -1).reshape(-1, 3)
    both = np.concatenate([we, sn])
    return both[(both >= 0).all(1)]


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


def _layout_part(td: TideData, part: str) -> tuple[list[int], list[str]]:
    if part == "harbours":
        return [nearest_ocean_cell(td, la, lo) for la, lo in HARBOUR_GAUGES.values()], list(HARBOUR_GAUGES)
    if part.startswith("harbours~"):                       # leave one harbour out (0-based index)
        drop = int(part.split("~")[1])
        names = [n for i, n in enumerate(HARBOUR_GAUGES) if i != drop]
        return [nearest_ocean_cell(td, *HARBOUR_GAUGES[n]) for n in names], names
    if part.startswith("random:"):
        _, n, seed = part.split(":")
        rng = np.random.default_rng(int(seed))
        idx = np.sort(rng.choice(td.n_ocean, size=int(n), replace=False))
        return [int(i) for i in idx], [f"G{i}" for i in range(len(idx))]
    if part == "real" or part.startswith("real~"):        # the free real tide gauges in the wide box
        from .realgauges import REAL_GAUGES
        drop = int(part.split("~")[1]) if "~" in part else -1
        codes = [c for i, c in enumerate(REAL_GAUGES) if i != drop]
        return ([nearest_ocean_cell(td, *REAL_GAUGES[c][1:]) for c in codes], [f"real:{c}" for c in codes])
    if part.startswith("pt:"):                             # one gauge at a position: pt:LAT:LON
        _, la, lo = part.split(":")
        return [nearest_ocean_cell(td, float(la), float(lo))], [part]
    if part.startswith("coast:"):                          # N random cells next to land: coast:N:SEED
        _, n, seed = part.split(":")
        dist = distance_to_land(td)
        cand = np.flatnonzero(dist[td.rows, td.cols] == 1)
        rng = np.random.default_rng(int(seed))
        idx = np.sort(rng.choice(cand, size=int(n), replace=False))
        return [int(i) for i in idx], [f"coast{i}" for i in range(len(idx))]
    raise ValueError(f"unknown gauge layout part {part!r}")


def gauge_layout(td: TideData, spec: str) -> tuple[np.ndarray, list[str]]:
    """Return (ocean-cell indices, labels) for a gauge layout.

    spec is one part, or several joined with "+" (duplicate cells are dropped):
        harbours          five virtual gauges at island harbours
        harbours~K        the same without harbour K (0-based; leave-one-out)
        random:N:SEED     N cells chosen uniformly at random
        real              the real tide gauges (Jersey, Dielette, Cherbourg; wide box)
        real~K            the same without real gauge K (0-based; leave-one-out)
        pt:LAT:LON        one gauge at the nearest sea cell
        coast:N:SEED      N random sea cells next to land
    e.g. "real+pt:49.455:-2.528" = the real gauges plus one at St Peter Port.
    """
    idx: list[int] = []
    labels: list[str] = []
    for part in spec.split("+"):
        i_part, l_part = _layout_part(td, part)
        for i, lab in zip(i_part, l_part):
            if i not in idx:
                idx.append(i); labels.append(lab)
    return np.array(idx, dtype=int), labels
