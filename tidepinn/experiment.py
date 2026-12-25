"""Glue shared by the numbered scripts: run a method, get test-period
predictions in one common format, score them."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import baselines, harmonics, metrics
from .data import PROCESSED_NAME, TideData
from .geometry import Domain, gauge_layout
from .region import REGION

DEFAULT_SPLIT = "2025-10-01T00:00:00"
OUT_DIR = Path(REGION["out_dir"])

# name: (processed data file, output folder). "channel" is the region's main box
# (the name is historical: the published study is in the English Channel).
REGIONS = {"channel": (Path(REGION["data_dir"]) / PROCESSED_NAME, OUT_DIR)}
REGIONS.update({name: (Path(b["data_dir"]) / PROCESSED_NAME, Path(b.get("out_dir", OUT_DIR / name)))
                for name, b in REGION["extra_boxes"].items()})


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


# Names used in every results file
SIMPLE = "classical"                                    # prefix of the two simple methods above
SOLVER = "variational inverse (grid solver)"
PINN = "PINN (physics-informed)"
HYBRID = "hybrid (mean of PINN and grid solver)"


def solver_coefs(td: TideData, spec: str, split: str = DEFAULT_SPLIT, cache: Path | None = None,
                 gauge_data: str = "model"):
    """Coefficients of the variational inverse for one layout (about half a minute). With
    `cache` (an .npz path) the solution is stored, and reused while its settings and
    the sea level it was fitted to stay the same."""
    from .inverse import InverseConfig, variational_inverse
    train, _ = td.time_split(split)
    g, labels = gauge_layout(td, spec)
    if gauge_data == "real":
        from .realgauges import inject
        td = inject(td, g, labels, train)
    cfg = InverseConfig()
    key = json.dumps([asdict(cfg), spec, split, gauge_data, [int(i) for i in g], round(float(np.nansum(td.h[train][:, g], dtype=float)), 3)])
    if cache is not None and cache.exists():
        with np.load(cache) as z:
            if str(z["key"]) == key:
                return tuple(z["coefs"].astype(np.float64))
    coefs = variational_inverse(td, g, train, harmonics.omegas_rad_per_hour(), cfg)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, coefs=np.stack(coefs).astype(np.float32), key=key)
    return coefs


def solver_cache(spec: str) -> Path:
    return OUT_DIR / layout_tag(spec) / "solver.npz"


def hybrid_coefs(pinn, solver):
    """The plain average of the two. Equal weights, fixed in advance: nothing is fitted."""
    return tuple(0.5 * (a + b) for a, b in zip(pinn, solver))


def pinn_coefs(model, td: TideData):
    from .train import cell_norm
    xn, yn = cell_norm(td, grid=getattr(model, "train_grid", None))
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
