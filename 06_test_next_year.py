#!/usr/bin/env python3
"""Step 6: the hardest test. Score every method on a year it has never seen.

    python 06_test_next_year.py            # default: 2026

All methods were fitted on Jan-Sep 2025 gauge data only. Here they predict
the whole of 2026 (data/amm15_*_2026.nc), hour by hour, and are scored against
the AMM15 truth. Writes outputs/<layout>/metrics_<year>.json, outputs/references_<year>.json
and outputs/results_<year>.md.

Caveat: the 18.6-year lunar nodal cycle slowly changes tide amplitudes
(by up to a few % for M2 between years) and no method here corrects for it,
so every method, including the harmonic oracle, is a little worse in 2026.
"""

import argparse

import numpy as np

from tidepinn.region import REGION
from tidepinn import baselines, data, experiment, harmonics, metrics
from tidepinn.geometry import gauge_layout
from tidepinn.train import load_model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--data-dir", default=REGION["data_dir"])
    ap.add_argument("--split", default=experiment.DEFAULT_SPLIT)
    args = ap.parse_args()

    td = data.load()
    tdy = data.load_year_like(args.data_dir, args.year, td)
    every_hour = np.ones(tdy.t_hours.size, bool)
    om = harmonics.omegas_rad_per_hour()
    out = experiment.OUT_DIR
    none_idx = np.array([], dtype=int)

    def run(coefs, g):
        return metrics.evaluate(tdy, every_hour, g, *experiment.coef_predictions(coefs, tdy.t_hours, om))

    train, _ = td.time_split(args.split)
    oracle = run(baselines.harmonic_oracle(td, train, om), none_idx)
    zero = np.zeros((tdy.t_hours.size, td.n_ocean))
    no_current = metrics.evaluate(tdy, every_hour, none_idx, None, zero, zero)
    experiment.save_json({"harmonic oracle (fitted to TRUE currents; upper bound)": oracle,
                          "no current (u = v = 0)": no_current}, out / f"references_{args.year}.json")

    rows = []
    for d in sorted(p for p in out.iterdir() if (p / "pinn.pt").exists()):
        model, ck = load_model(d / "pinn.pt")
        spec = ck["config"]["layout"]
        g, _ = gauge_layout(td, spec)
        res = {k: run(c, g) for k, c in experiment.baseline_coefs(td, spec, args.split).items()}
        best = min(res, key=lambda k: res[k]["vector_rmse_ms"])
        pinn = experiment.pinn_coefs(model, td)
        solver = experiment.solver_coefs(td, spec, args.split, experiment.solver_cache(spec))
        res[experiment.SOLVER] = run(solver, g)
        res[experiment.PINN] = run(pinn, g)
        res[experiment.HYBRID] = run(experiment.hybrid_coefs(pinn, solver), g)
        experiment.save_json(res, d / f"metrics_{args.year}.json")
        rows.append((d.name, *(res[k] for k in (best, experiment.SOLVER, experiment.PINN, experiment.HYBRID))))
        print(f"{d.name}: simple classical, solver, PINN, hybrid = "
              + ", ".join(f"{m['vector_rmse_ms']:.3f}" for m in rows[-1][1:]) + " m/s", flush=True)

    lines = [
        f"# Results on an unseen year: {args.year} ({tdy.t_hours.size // 24} days of hourly data)",
        "",
        "Every method was fitted on Jan-Sep 2025 sea level at the gauges only.",
        f"Reference: no current at all = {no_current['vector_rmse_ms']:.3f} m/s; harmonic fit to the "
        f"TRUE 2025 currents (upper bound) = {oracle['vector_rmse_ms']:.3f} m/s current, "
        f"{oracle['h_rmse_ungauged_m']:.3f} m sea level.",
        "",
    ]
    for title, key in (("Currents: error in m/s", "vector_rmse_ms"), ("Sea level: error in m", "h_rmse_ungauged_m")):
        lines += [f"## {title}", "", "| Gauges | Simple classical | Grid solver | PINN | PINN + grid solver (average) |",
                  "|---|---|---|---|---|"]
        lines += [f"| {tag} | " + " | ".join(f"{m[key]:.3f}" for m in ms) + " |" for tag, *ms in rows] + [""]
    (out / f"results_{args.year}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
