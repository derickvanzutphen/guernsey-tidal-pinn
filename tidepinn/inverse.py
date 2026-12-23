"""Variational inverse on the grid: the strongest classical opponent of the PINN.

The same information as the PINN (sea level at the gauges, the sea-bed depth, the
shallow-water equations), but solved directly instead of by training a network. For
each tidal constituent the unknowns are the complex amplitudes (eta, U, V) at every
sea cell, and we minimise a weighted sum of squares:

    gauge misfit + momentum residual + mass residual + roughness of eta, U and V

This is the idea behind tidal inversion software such as OTIS (Egbert & Erofeeva
2002), here with weak constraints throughout. The equations are linear per
constituent once bottom drag is linearised, so the minimum is one sparse solve.

  * Drag |U|U is linearised with the local M2 speed (iterated); the weaker
    constituents feel 1.5 times the M2 drag (Jeffreys 1970; Pingree 1983).
  * The mass balance is averaged over blocks of (2 mass_avg + 1)^2 quads: the
    re-gridded AMM15 currents only conserve water approximately at single points.
  * Advection and finite-amplitude effects create the mean flow and the shallow-water
    constituents (M4, MS4, ...): they are computed in the time domain from a first
    solution and drive a second solve of those constituents only. (Feeding them back
    into M2 made M2 slightly worse on the tuning layouts.)

Settings were tuned on ten gauge layouts that are NOT in the published table
(random:25:100-103, random:10:100-102, coast:5:100-102) plus random:25:0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import harmonics
from .constants import CONSTITUENTS_DEG_PER_HOUR, GRAVITY, M2_RAD_PER_S, MIN_DEPTH, OMEGA_EARTH, R_EARTH
from .data import TideData
from .geometry import ocean_quads, wet_triples


# The mean flow and the constituents made (mostly) by nonlinear effects in shallow water.
# Their currents are as small as the errors of the equations, so they get a prior
# centred on zero; the astronomical tides do not.
SHALLOW = ("MU2", "MSF", "MM", "MF", "SSA", "SA", "M3", "M4", "MS4", "MN4", "S4", "M6", "2MS6", "2MN6", "2SM6", "M8")


@dataclass
class InverseConfig:
    w_data: float = 1e3
    w_mom: float = 1.0
    w_mass: float = 3e-4
    w_smooth: float = 3.0          # roughness of the currents
    w_smooth_h: float = 1e3        # roughness of sea level
    w_amp: float = 1.0             # pull towards zero, only for the SHALLOW constituents
    mass_avg: int = 1              # half-width (quads) of the mass-balance averaging blocks
    drag: float = 0.0035
    minor_drag: float = 1.5
    drag_iters: int = 2
    nonlinear: bool = True         # a second pass drives the SHALLOW constituents with the nonlinear terms


class Operators:
    """Finite differences at the centres of fully wet grid quads."""

    def __init__(self, td: TideData, mass_avg: int):
        import scipy.sparse as sp
        self.sp = sp
        q = ocean_quads(td)
        n, m = td.n_ocean, len(q)
        k = -np.ones(td.ocean.shape, int)
        k[td.rows, td.cols] = np.arange(n)
        r, c = q.T
        corners = np.concatenate([k[r, c], k[r, c + 1], k[r + 1, c], k[r + 1, c + 1]])
        lat = np.deg2rad(0.5 * (td.lat[r] + td.lat[r + 1]))
        dx = R_EARTH * np.cos(lat) * np.deg2rad(td.lon[1] - td.lon[0])
        dy = np.full(m, R_EARTH * np.deg2rad(td.lat[1] - td.lat[0]))
        row = np.tile(np.arange(m), 4)

        def op(*w):
            return sp.csr_matrix((np.concatenate([np.broadcast_to(a, m) for a in w]), (row, corners)), (m, n))

        self.n, self.m = n, m
        self.avg = op(0.25, 0.25, 0.25, 0.25)
        self.dx = op(-0.5 / dx, 0.5 / dx, -0.5 / dx, 0.5 / dx)
        self.dy = op(-0.5 / dy, -0.5 / dy, 0.5 / dy, 0.5 / dy)
        self.f = 2.0 * OMEGA_EARTH * np.sin(lat)
        self.tan_r = np.tan(lat) / R_EARTH
        self.depth = td.depth[td.rows, td.cols]
        self.depth_q = self.avg @ self.depth

        tri = wet_triples(td)                                     # second differences along wet triples
        nr = len(tri)
        self.lap = sp.csr_matrix((np.tile([1.0, -2.0, 1.0], nr), (np.repeat(np.arange(nr), 3), tri.ravel())), (nr, n))

        index = {(int(a), int(b)): i for i, (a, b) in enumerate(q)}
        rows, cols, vals = [], [], []
        w = range(-mass_avg, mass_avg + 1)
        for i, (a, b) in enumerate(q):
            near = [index[(a + da, b + db)] for da in w for db in w if (a + da, b + db) in index]
            rows += [i] * len(near); cols += near; vals += [1.0 / len(near)] * len(near)
        self.block = sp.csr_matrix((vals, (rows, cols)), (m, m))


def _solve_constituent(o: Operators, cfg: InverseConfig, omega: float, r: np.ndarray, gauge_idx, obs,
                       forcing=None, w_amp: float = 0.0) -> np.ndarray:
    """(3, N) complex (eta, U, V) for one frequency (rad/s) and drag rate r (1/s)."""
    import scipy.sparse.linalg as sla
    sp, d = o.sp, o.sp.diags
    n, m, g, nl = o.n, o.m, len(gauge_idx), o.lap.shape[0]
    iw = 1j * omega
    depth = d(o.depth)
    mom = np.sqrt(cfg.w_mom / m) / M2_RAD_PER_S
    mass = np.sqrt(cfg.w_mass / m) / M2_RAD_PER_S
    dat, su, sh = np.sqrt(cfg.w_data / g), np.sqrt(cfg.w_smooth / nl), np.sqrt(cfg.w_smooth_h / nl)
    amp = np.sqrt(w_amp / n) * sp.eye(n)
    at_gauges = sp.csr_matrix((np.ones(g), (np.arange(g), gauge_idx)), (g, n))
    J = sp.bmat([
        [mom * GRAVITY * o.dx, mom * d(iw + r) @ o.avg, -mom * d(o.f) @ o.avg],
        [mom * GRAVITY * o.dy, mom * d(o.f) @ o.avg, mom * d(iw + r) @ o.avg],
        [mass * iw * o.block @ o.avg, mass * o.block @ o.dx @ depth,
         mass * o.block @ (o.dy - d(o.tan_r) @ o.avg) @ depth],
        [dat * at_gauges, None, None],
        [None, su * o.lap, None], [None, None, su * o.lap], [sh * o.lap, None, None],
        [None, amp, None], [None, None, amp]]).tocsc()
    b = np.zeros(J.shape[0], complex)
    if forcing is not None:
        b[:m], b[m:2 * m], b[2 * m:3 * m] = mom * forcing[0], mom * forcing[1], mass * (o.block @ forcing[2])
    b[3 * m:3 * m + g] = dat * obs
    order = np.arange(3 * n).reshape(3, n).T.ravel()              # unknowns grouped by cell
    J = J[:, order]
    JH = J.conj().T
    x = np.empty(3 * n, complex)
    lu = sla.splu((JH @ J + 1e-9 * sp.eye(3 * n)).tocsc(), permc_spec="MMD_AT_PLUS_A",
                  diag_pivot_thresh=0.0, options={"SymmetricMode": True})     # Hermitian, positive definite
    x[order] = lu.solve(JH @ b)
    return x.reshape(3, n)


def _nonlinear_forcing(o: Operators, cfg: InverseConfig, X, omegas, t_hours, r_lin):
    """Minus the (nonlinear - linearised) terms, projected on the constituents: (3, 1+K, M)."""
    B = harmonics.basis(t_hours, omegas)
    P = np.linalg.pinv(B)
    n = o.n
    c = [harmonics.from_complex(X[0, j].real, X[1:, j]) for j in range(3)]
    at = lambda j, op: B @ (op @ c[j].T).T                          # noqa: E731
    h, u, v = (at(j, o.avg) for j in range(3))
    s = np.sqrt(u * u + v * v)
    H = np.maximum(o.depth_q + h, MIN_DEPTH)
    fx = cfg.drag * s * u / H + u * at(1, o.dx) + v * at(1, o.dy) - u * v * o.tan_r
    fy = cfg.drag * s * v / H + u * at(2, o.dx) + v * at(2, o.dy) + u * u * o.tan_r
    eta = B @ c[0]
    fm = (o.dx @ (eta * (B @ c[1])).T + o.dy @ (eta * (B @ c[2])).T).T
    out = []
    for i, field in enumerate((fx, fy, fm)):
        mean, A = harmonics.to_complex(P @ field)
        N = np.concatenate([mean[None].astype(complex), A])
        if i < 2:
            N -= r_lin * np.stack([o.avg @ X[k, i + 1] for k in range(X.shape[0])])
        out.append(-N)
    return np.stack(out)


def variational_inverse(td: TideData, gauge_idx, train, omegas, cfg: InverseConfig | None = None):
    """Harmonic coefficients (coef_h, coef_u, coef_v), each (1+2K, N)."""
    cfg = cfg or InverseConfig()
    o = Operators(td, cfg.mass_avg)
    mean_g, A_g = harmonics.to_complex(harmonics.fit(td.t_hours[train], td.h[train][:, gauge_idx], omegas))
    obs = np.concatenate([mean_g[None].astype(complex), A_g])       # (1+K, G)
    w = np.concatenate([[0.0], omegas]) / 3600.0                    # rad/s; 0 = the mean flow
    m2 = 1 + list(CONSTITUENTS_DEG_PER_HOUR).index("M2")

    speed = np.ones(o.m)                                            # typical M2 speed, m/s
    for _ in range(cfg.drag_iters):
        x = _solve_constituent(o, cfg, w[m2], cfg.drag * speed / o.depth_q, gauge_idx, obs[m2])
        rms = np.sqrt(0.5 * (np.abs(o.avg @ x[1]) ** 2 + np.abs(o.avg @ x[2]) ** 2))
        speed = np.maximum(1.2 * rms, 0.05)                         # 8/(3 pi) sqrt(2) = 1.2
    r = np.outer(np.where(np.arange(w.size) == m2, 1.0, cfg.minor_drag), cfg.drag * speed / o.depth_q)
    names = ["mean"] + list(CONSTITUENTS_DEG_PER_HOUR)
    shallow = [k for k, name in enumerate(names) if name == "mean" or name in SHALLOW]
    X = np.stack([_solve_constituent(o, cfg, w[k], r[k], gauge_idx, obs[k],
                                     w_amp=cfg.w_amp if k in shallow else 0.0) for k in range(w.size)])
    if cfg.nonlinear:
        F = _nonlinear_forcing(o, cfg, X, omegas, td.t_hours[train][::3].astype(np.float64), r)
        for k in shallow:
            X[k] = _solve_constituent(o, cfg, w[k], r[k], gauge_idx, obs[k], F[:, k], cfg.w_amp)
    return tuple(harmonics.from_complex(X[0, j].real, X[1:, j]) for j in range(3))
