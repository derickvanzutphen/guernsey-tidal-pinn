#!/usr/bin/env python3
"""How the grid solver's settings were chosen (tidepinn/inverse.py). About 2 minutes.

    python tools/tune_solver.py            # writes outputs/solver_tuning.md

Only the main tide (M2) is solved, on ten gauge layouts that are NOT in the published
results table. One setting is changed at a time from the chosen ones.
Error = time-RMS vector error of the M2 current over all sea cells, in m/s.
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from tidepinn import experiment, harmonics                                      # noqa: E402
from tidepinn.constants import CONSTITUENTS_DEG_PER_HOUR, M2_RAD_PER_S          # noqa: E402
from tidepinn.geometry import gauge_layout                                      # noqa: E402
from tidepinn.inverse import InverseConfig, Operators, _solve_constituent       # noqa: E402

GROUPS = {"25 random": [f"random:25:{s}" for s in range(100, 104)],
          "10 random": [f"random:10:{s}" for s in range(100, 103)],
          "5 coastal": [f"coast:5:{s}" for s in range(100, 103)]}
VARIANTS = [("chosen settings", {}),
            ("friction 0.0025 (the PINN's value)", {"drag": 0.0025}), ("friction 0.005", {"drag": 0.005}),
            ("mass balance at single points", {"mass_avg": 0}), ("mass balance over bigger blocks", {"mass_avg": 2}),
            ("mass weight / 3", {"w_mass": 1e-4}), ("mass weight x 10", {"w_mass": 3e-3}),
            ("rougher sea level allowed (weight 1)", {"w_smooth_h": 1.0}),
            ("smoother sea level (weight 10,000)", {"w_smooth_h": 1e4}),
            ("rougher currents allowed (weight 0.3)", {"w_smooth": 0.3}), ("smoother currents (weight 10)", {"w_smooth": 10.0}),
            ("gauges trusted much less (weight 1.7)", {"w_data": 1.7})]
SITES: dict = {}


def setup() -> tuple:
    """The grid and the true M2 amplitudes: all the workers need (a few hundred kB)."""
    td = experiment.load_region()
    train, _ = td.time_split(experiment.DEFAULT_SPLIT)
    k = list(CONSTITUENTS_DEG_PER_HOUR).index("M2")
    om = harmonics.omegas_rad_per_hour()
    m2 = [harmonics.to_complex(harmonics.fit(td.t_hours[train], f[train], om))[1][k] for f in (td.h, td.u, td.v)]
    empty = np.zeros((1, td.n_ocean), np.float32)
    return replace(td, t_hours=np.zeros(1), h=empty, u=empty, v=empty), m2


def init(td, m2):
    SITES.update(td=td, m2=m2)


def error(cfg: InverseConfig, spec: str) -> float:
    td, (h, u, v) = SITES["td"], SITES["m2"]
    o = Operators(td, cfg.mass_avg)
    g, _ = gauge_layout(td, spec)
    speed = np.ones(o.m)
    for _ in range(cfg.drag_iters):
        x = _solve_constituent(o, cfg, M2_RAD_PER_S, cfg.drag * speed / o.depth_q, g, h[g])
        speed = np.maximum(1.2 * np.sqrt(0.5 * (np.abs(o.avg @ x[1]) ** 2 + np.abs(o.avg @ x[2]) ** 2)), 0.05)
    return float(np.sqrt(0.5 * np.mean(np.abs(x[1] - u) ** 2 + np.abs(x[2] - v) ** 2)))


def main():
    lines = ["# How the grid solver's settings were chosen", "", *__doc__.strip().splitlines()[4:], "",
             "| Setting changed | " + " | ".join(GROUPS) + " | mean of all ten |", "|---|" + "---|" * (len(GROUPS) + 1)]
    with Pool(max(1, (os.cpu_count() or 2) // 2), init, setup()) as pool:
        jobs = [(name, {s: pool.apply_async(error, (replace(InverseConfig(), **kw), s)) for g in GROUPS.values() for s in g})
                for name, kw in VARIANTS]
        for name, res in jobs:
            e = {s: r.get() for s, r in res.items()}
            cells = [np.mean([e[s] for s in g]) for g in GROUPS.values()] + [np.mean(list(e.values()))]
            lines.append(f"| {name} | " + " | ".join(f"{c:.3f}" for c in cells) + " |")
            print(lines[-1], flush=True)
    (experiment.OUT_DIR / "solver_tuning.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
