"""Classical harmonic analysis: a tide as a sum of fixed-frequency sinusoids.

A field f(t) is written as
    f(t) = c0 + sum_k [ a_k cos(w_k t) + b_k sin(w_k t) ]
so with complex amplitude A_k = a_k - i b_k,  f(t) = c0 + Re sum_k A_k e^{i w_k t}.
Nodal (18.6-year) modulation is ignored: it is constant to within ~1% over a year.
"""

from __future__ import annotations

import numpy as np

from .constants import CONSTITUENTS_DEG_PER_HOUR


def omegas_rad_per_hour(names: list[str] | None = None) -> np.ndarray:
    names = names or list(CONSTITUENTS_DEG_PER_HOUR)
    return np.deg2rad(np.array([CONSTITUENTS_DEG_PER_HOUR[n] for n in names], dtype=np.float64))


def basis(t_hours: np.ndarray, omegas: np.ndarray) -> np.ndarray:
    """Design matrix [1, cos(w t)..., sin(w t)...], shape (T, 1 + 2K).

    Computed in float64: w*t reaches ~1e6 degrees in a year, which float32
    would represent with an error of ~0.1 rad."""
    t = np.asarray(t_hours, np.float64)[:, None]
    wt = t * np.asarray(omegas, np.float64)[None, :]
    return np.concatenate([np.ones((t.shape[0], 1)), np.cos(wt), np.sin(wt)], axis=1)


def basis_dt(t_hours: np.ndarray, omegas: np.ndarray) -> np.ndarray:
    """d/dt of `basis`, per HOUR, shape (T, 1 + 2K)."""
    t = np.asarray(t_hours, np.float64)[:, None]
    w = np.asarray(omegas, np.float64)[None, :]
    wt = t * w
    return np.concatenate([np.zeros((t.shape[0], 1)), -w * np.sin(wt), w * np.cos(wt)], axis=1)


def fit(t_hours: np.ndarray, y: np.ndarray, omegas: np.ndarray) -> np.ndarray:
    """Least-squares harmonic fit. y: (T,) or (T, N). Returns coefficients (1+2K, N)."""
    G = basis(t_hours, omegas)
    y2 = y.reshape(y.shape[0], -1).astype(np.float64)
    ok = np.isfinite(y2)
    if ok.all():
        coef, *_ = np.linalg.lstsq(G, y2, rcond=None)
        return coef
    coef = np.empty((G.shape[1], y2.shape[1]))     # gaps (real gauges): fit each column on its own rows
    for j in range(y2.shape[1]):
        coef[:, j], *_ = np.linalg.lstsq(G[ok[:, j]], y2[ok[:, j], j], rcond=None)
    return coef


def predict(coef: np.ndarray, t_hours: np.ndarray, omegas: np.ndarray) -> np.ndarray:
    """Evaluate fitted coefficients (1+2K, N) at times -> (T, N)."""
    return basis(t_hours, omegas) @ coef


def to_complex(coef: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split (1+2K, N) real coefficients into (mean (N,), complex A (K, N))."""
    K = (coef.shape[0] - 1) // 2
    return coef[0], coef[1:1 + K] - 1j * coef[1 + K:]


def from_complex(mean: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Inverse of `to_complex`."""
    return np.concatenate([mean[None], A.real, -A.imag], axis=0)


def amplitude_phase(coef: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Amplitude (K, N) and phase lag in degrees (K, N) for each constituent."""
    _, A = to_complex(coef)
    return np.abs(A), np.degrees(-np.angle(A)) % 360.0
