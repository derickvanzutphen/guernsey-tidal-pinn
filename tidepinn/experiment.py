"""Glue shared by the numbered scripts: run a method, get test-period
predictions in one common format, score them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import baselines, harmonics, metrics
from .data import TideData
from .geometry import Domain, gauge_layout

DEFAULT_SPLIT = "2025-10-01T00:00:00"
OUT_DIR = Path("outputs")


REGIONS = {  # name: (processed data file, output folder)
    "channel": (Path("data") / "processed_amm15_2025.npz", OUT_DIR),
    "wide": (Path("data") / "wide" / "processed_amm15_2025.npz", OUT_DIR / "wide"),
}


def load_region(region: str = "channel") -> TideData:
    """'channel' = the main 72 x 77 km box; 'wide' = 49.1-49.9 N, 3.0-1.5 W, which
    also contains the real tide gauges at Jersey, Dielette and Cherbourg."""
    from . import data
    return data.load(REGIONS[region][0])


def out_dir(region: str = "channel") -> Path:
    return REGIONS[region][1]


def layout_tag(spec: str) -> str:
    """'random:25:0' -> 'random-25-s0' (safe as a folder name)."""
    if spec.startswith("random:") and "+" not in spec:
        _, n, seed = spec.split(":")
        return f"random-{n}-s{seed}"
    return spec.replace("~", "-minus").replace(":", "-").replace("+", "_")


def coef_predictions(coefs, t_hours, omegas):
    """Harmonic coefficients (h, u, v), each (1+2K, N) or None -> fields (T, N) or None."""
    return [None if c is None else harmonics.predict(c, t_hours, omegas) for c in coefs]


def baseline_coefs(td: TideData, spec: str, split: str = DEFAULT_SPLIT, gauge_data: str = "model") -> dict:
    """Harmonic coefficient fields for every classical method on one gauge layout.
    gauge_data="real": the real gauges in the layout give their observed sea level."""
    om = harmonics.omegas_rad_per_hour()
    domain = Domain.from_data(td)
    train, _ = td.time_split(split)
    g, labels = gauge_layout(td, spec)
    if gauge_data == "real":
        from .realgauges import inject
        td = inject(td, g, labels, train)
    out = {}
    for surface in ("tps", "quadratic"):
        h = baselines.spline_tide(td, g, train, om, domain, surface)
        u, v = baselines.linear_inversion(td, g, train, om, domain, surface)
        out[f"classical ({surface} + linear inversion)"] = (h, u, v)
    return out


def pinn_coefs(model, td: TideData):
    from .train import cell_norm
    xn, yn = cell_norm(td)
    c = model.harmonic_coefficients(xn, yn)          # (3, P, N)
    return c[0], c[1], c[2]


def score(td: TideData, coefs, spec: str, split: str = DEFAULT_SPLIT, currents: bool = True) -> dict:
    om = harmonics.omegas_rad_per_hour()
    _, test = td.time_split(split)
    g, _ = gauge_layout(td, spec)
    h, u, v = coef_predictions(coefs, td.t_hours[test], om)
    if not currents:
        u = v = None
    return metrics.evaluate(td, test, g, h, u, v)


def reference_scores(td: TideData, split: str = DEFAULT_SPLIT) -> dict:
    """Layout-independent references: the harmonic oracle and 'no current'."""
    om = harmonics.omegas_rad_per_hour()
    train, test = td.time_split(split)
    oracle = baselines.harmonic_oracle(td, train, om)
    zero = np.zeros((int(test.sum()), td.n_ocean))
    none_idx = np.array([], dtype=int)
    return {
        "harmonic oracle (fitted to TRUE currents; upper bound)":
            metrics.evaluate(td, test, none_idx, *coef_predictions(oracle, td.t_hours[test], om)),
        "no current (u = v = 0)": metrics.evaluate(td, test, none_idx, None, zero, zero),
    }


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2)
