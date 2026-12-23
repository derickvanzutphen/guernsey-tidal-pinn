"""Non-ML baselines. Every method sees exactly what the PINN sees: sea level at
the gauge cells during the training period, plus the bathymetry.

1. spline_tide       harmonic analysis at each gauge, then thin-plate-spline
                     interpolation of the complex harmonic constants.
2. linear_inversion  sea-surface slopes of (1), turned into currents by
                     solving the linearised shallow-water momentum equations
                     constituent by constituent:
                         (i w + r) U - f V = -g dEta/dx
                         f U + (i w + r) V = -g dEta/dy
                     with linearised bottom friction r = (8 / 3 pi) Cd U0 / H.
3. harmonic_oracle   NOT a fair competitor: fits the TRUE currents at every
                     cell. It shows the best a tidal (harmonic) model could
                     do, because non-tidal weather-driven flow is unpredictable
                     from tides alone.
"""

from __future__ import annotations

import numpy as np

from . import harmonics
from .constants import DRAG_COEFF, GRAVITY, OMEGA_EARTH
from .data import TideData
from .geometry import Domain


class ThinPlateSpline:
    """2D thin-plate spline (exact interpolation when smooth=0). Works on
    complex values, so it interpolates amplitude and phase together."""

    def __init__(self, x: np.ndarray, y: np.ndarray, values: np.ndarray, smooth: float = 0.0):
        self.x = np.asarray(x, np.float64); self.y = np.asarray(y, np.float64)
        n = self.x.size
        K = self._kernel(self._dist(self.x, self.y)) + smooth * np.eye(n)
        P = np.stack([np.ones(n), self.x, self.y], 1)
        A = np.block([[K, P], [P.T, np.zeros((3, 3))]])
        vals = np.asarray(values)
        vals2 = vals.reshape(n, -1)
        rhs = np.concatenate([vals2, np.zeros((3, vals2.shape[1]), vals2.dtype)], 0)
        sol = np.linalg.solve(A, rhs)
        self.w, self.a = sol[:n], sol[n:]
        self.out_shape = vals.shape[1:]

    def _dist(self, xq, yq):
        return np.sqrt((xq[:, None] - self.x[None]) ** 2 + (yq[:, None] - self.y[None]) ** 2)

    @staticmethod
    def _kernel(r):
        with np.errstate(divide="ignore", invalid="ignore"):
            k = r ** 2 * np.log(r)
        return np.nan_to_num(k)

    def __call__(self, xq, yq):
        xq = np.asarray(xq, np.float64); yq = np.asarray(yq, np.float64)
        out = self._kernel(self._dist(xq, yq)) @ self.w \
            + np.stack([np.ones_like(xq), xq, yq], 1) @ self.a
        return out.reshape((xq.size,) + self.out_shape)

    def grad(self, xq, yq):
        """(d/dx, d/dy) of the spline, in value units per input unit."""
        xq = np.asarray(xq, np.float64); yq = np.asarray(yq, np.float64)
        dx = xq[:, None] - self.x[None]; dy = yq[:, None] - self.y[None]
        r = np.sqrt(dx ** 2 + dy ** 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            g = np.where(r > 0, 2.0 * np.log(r) + 1.0, 0.0)
        gx = (g * dx) @ self.w + self.a[1]
        gy = (g * dy) @ self.w + self.a[2]
        shape = (xq.size,) + self.out_shape
        return gx.reshape(shape), gy.reshape(shape)


class QuadraticSurface:
    """Least-squares quadratic surface a + bx + cy + dx^2 + exy + fy^2: a smooth
    alternative to the spline that cannot overshoot between gauges. Falls back
    to a plane when there are fewer than 6 gauges."""

    def __init__(self, x, y, values):
        self.order = 2 if np.asarray(x).size >= 6 else 1
        A = self._design(np.asarray(x, np.float64), np.asarray(y, np.float64))
        vals = np.asarray(values)
        self.coef, *_ = np.linalg.lstsq(A, vals.reshape(len(A), -1), rcond=None)
        self.out_shape = vals.shape[1:]

    def _design(self, x, y):
        cols = [np.ones_like(x), x, y]
        if self.order == 2:
            cols += [x * x, x * y, y * y]
        return np.stack(cols, 1)

    def __call__(self, xq, yq):
        xq = np.asarray(xq, np.float64); yq = np.asarray(yq, np.float64)
        return (self._design(xq, yq) @ self.coef).reshape((xq.size,) + self.out_shape)

    def grad(self, xq, yq):
        xq = np.asarray(xq, np.float64); yq = np.asarray(yq, np.float64)
        c = self.coef
        gx = np.broadcast_to(c[1], (xq.size,) + c[1].shape).copy()
        gy = np.broadcast_to(c[2], (xq.size,) + c[2].shape).copy()
        if self.order == 2:
            gx = gx + 2 * xq[:, None] * c[3] + yq[:, None] * c[4]
            gy = gy + xq[:, None] * c[4] + 2 * yq[:, None] * c[5]
        shape = (xq.size,) + self.out_shape
        return gx.reshape(shape), gy.reshape(shape)


def _gauge_spline(td: TideData, gauge_idx, train, omegas, domain: Domain, surface: str = "tps"):
    lat_g, lon_g = td.cell_latlon(gauge_idx)
    xg, yg = domain.metric_km(lat_g, lon_g)
    coef_g = harmonics.fit(td.t_hours[train], td.h[train][:, gauge_idx], omegas)   # (1+2K, G); NaN-safe
    mean_g, A_g = harmonics.to_complex(coef_g)
    vals = np.concatenate([mean_g[None].astype(complex), A_g], 0).T               # (G, 1+K)
    if surface == "tps":
        return ThinPlateSpline(xg, yg, vals)
    if surface == "quadratic":
        return QuadraticSurface(xg, yg, vals)
    raise ValueError(f"unknown surface {surface!r}")


def spline_tide(td: TideData, gauge_idx, train, omegas, domain: Domain,
                surface: str = "tps") -> np.ndarray:
    """Sea-level harmonic coefficients (1+2K, N) at every ocean cell."""
    tps = _gauge_spline(td, gauge_idx, train, omegas, domain, surface)
    lat, lon = td.cell_latlon()
    x, y = domain.metric_km(lat, lon)
    vals = tps(x, y)                                                              # (N, 1+K)
    return harmonics.from_complex(vals[:, 0].real, vals[:, 1:].T)


def linear_inversion(td: TideData, gauge_idx, train, omegas, domain: Domain,
                     surface: str = "tps", u_scale: float = 1.0, min_depth: float = 5.0):
    """Current harmonic coefficients (coef_u, coef_v), each (1+2K, N)."""
    tps = _gauge_spline(td, gauge_idx, train, omegas, domain, surface)
    lat, lon = td.cell_latlon()
    x, y = domain.metric_km(lat, lon)
    gx, gy = tps.grad(x, y)                        # per km, shape (N, 1+K)
    gx = gx / 1e3; gy = gy / 1e3                   # per metre
    H = np.maximum(td.depth[td.rows, td.cols], min_depth)
    r = (8.0 / (3.0 * np.pi)) * DRAG_COEFF * u_scale / H                  # (N,)
    f = 2.0 * OMEGA_EARTH * np.sin(np.deg2rad(lat))                       # (N,)
    w = np.concatenate([[0.0], omegas / 3600.0])                         # rad/s, (1+K,)
    a = 1j * w[None, :] + r[:, None]                                      # (N, 1+K)
    bx = -GRAVITY * gx; by = -GRAVITY * gy
    det = a ** 2 + f[:, None] ** 2
    U = (a * bx + f[:, None] * by) / det
    V = (-f[:, None] * bx + a * by) / det
    coef_u = harmonics.from_complex(U[:, 0].real, U[:, 1:].T)
    coef_v = harmonics.from_complex(V[:, 0].real, V[:, 1:].T)
    return coef_u, coef_v


def harmonic_oracle(td: TideData, train, omegas):
    """Harmonic fit of the TRUE fields at every cell (upper bound, not a competitor)."""
    t = td.t_hours[train]
    return (harmonics.fit(t, td.h[train], omegas),
            harmonics.fit(t, td.u[train], omegas),
            harmonics.fit(t, td.v[train], omegas))
