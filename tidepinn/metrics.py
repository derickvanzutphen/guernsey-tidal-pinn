"""Error metrics shared by every method, so comparisons are like for like.

Every method produces, for the TEST period, sea level and (optionally)
currents at every ocean cell. Sea level is scored on cells WITHOUT a gauge;
currents are scored on ALL cells, because no method ever sees a current.
"""

from __future__ import annotations

import numpy as np

from .constants import CURRENT_SITES
from .data import TideData
from .geometry import nearest_ocean_cell


def _rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)))


def evaluate(td: TideData, test, gauge_idx, h_pred=None, u_pred=None, v_pred=None) -> dict:
    """Predictions are (T_test, N) arrays; any of them may be None."""
    out: dict = {}
    if h_pred is not None:
        ungauged = np.setdiff1d(np.arange(td.n_ocean), gauge_idx)
        h_true = td.h[test]
        out["h_rmse_ungauged_m"] = _rmse(h_pred[:, ungauged], h_true[:, ungauged])
        if len(gauge_idx):
            out["h_rmse_at_gauges_m"] = _rmse(h_pred[:, gauge_idx], h_true[:, gauge_idx])
    if u_pred is not None and v_pred is not None:
        ut, vt = td.u[test].astype(np.float64), td.v[test].astype(np.float64)
        du, dv = u_pred - ut, v_pred - vt
        s_true, s_pred = np.hypot(ut, vt), np.hypot(u_pred, v_pred)
        vec_rmse = float(np.sqrt(np.mean(du ** 2 + dv ** 2)))
        out["u_rmse_ms"] = float(np.sqrt(np.mean(du ** 2)))
        out["v_rmse_ms"] = float(np.sqrt(np.mean(dv ** 2)))
        out["vector_rmse_ms"] = vec_rmse
        out["speed_rmse_ms"] = _rmse(s_pred, s_true)
        # 0 = perfect, 1 = no better than predicting "no current at all"
        out["relative_vector_error"] = vec_rmse / float(np.sqrt(np.mean(s_true ** 2)))
        sites = {}
        for name, (la, lo) in CURRENT_SITES.items():
            k = nearest_ocean_cell(td, la, lo)
            p_true = float(np.mean(s_true[:, k] ** 3))     # tidal power ~ speed cubed
            p_pred = float(np.mean(s_pred[:, k] ** 3))
            sites[name] = {
                "peak_speed_true_ms": float(np.percentile(s_true[:, k], 99)),
                "peak_speed_pred_ms": float(np.percentile(s_pred[:, k], 99)),
                "mean_cubed_speed_error_pct": 100.0 * (p_pred - p_true) / p_true,
            }
        out["sites"] = sites
    return out
