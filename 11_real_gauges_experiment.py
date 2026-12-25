#!/usr/bin/env python3
"""Step 11: REAL tide gauges as the inputs (wider area, 49.1-49.9 N, 3.0-1.5 W).

    python 11_real_gauges_experiment.py [--runs outputs/night/real] [--tag real_gauges_experiment]

Uses the runs made by tools/night_run.py and compares each with the classical
method given exactly the same inputs:
  * the 3 real gauges (Jersey, Dielette, Cherbourg) fed with MODEL sea level (control),
  * the same 3 gauges fed with their REAL observed sea level,
  * the real gauges plus a virtual gauge at St Peter Port (what a public Guernsey
    gauge would add),
  * leave-one-out: train on 2 real gauges, predict the REAL sea level of the third.
Currents are still scored against the AMM15 model (no public current measurements
exist here for 2025). Writes outputs/<tag>.{md,json} and outputs/figures/<tag>.png.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tidepinn import experiment, harmonics
from tidepinn.geometry import gauge_layout
from tidepinn.realgauges import REAL_GAUGES, inject
from tidepinn.region import REGION
from tidepinn.train import load_model

LABELS = {"real_gauges_model_data": "3 real gauges, fed MODEL sea level (control)",
          "real_gauges_real_data": "3 real gauges, fed REAL sea level",
          "real_gauges_plus_st_peter_port": "3 real gauges (real) + virtual St Peter Port"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="outputs/night/real")
    ap.add_argument("--tag", default="real_gauges_experiment")
    ap.add_argument("--download", action="store_true", help="first fetch the 2025 IOC data for the three gauges")
    args = ap.parse_args()
    if args.download:
        from tidepinn.realgauges import download
        for code in REAL_GAUGES:
            download(code, 2025)

    runs = {p.parent.name: json.loads(p.read_text()) for p in sorted(Path(args.runs).glob("*/result.json"))}
    if not runs:
        raise SystemExit(f"no finished runs in {args.runs}")
    td = experiment.load_region("wide")
    split = next(iter(runs.values()))["job"]["config"].get("split", experiment.DEFAULT_SPLIT)
    train, test = td.time_split(split)
    om = harmonics.omegas_rad_per_hour()
    refs = experiment.reference_scores(td, split)
    zero = refs["no current (u = v = 0)"]["vector_rmse_ms"]

    table, loo, series = [], [], None
    for name, r in runs.items():
        cfg = r["job"]["config"]
        cl = experiment.baseline_coefs(td, cfg["layout"], split, gauge_data=cfg["gauge_data"])
        scored = {k: (v, experiment.score(td, v, cfg["layout"], split)) for k, v in cl.items()}
        solver = experiment.solver_coefs(td, cfg["layout"], split, Path(args.runs) / name / "solver.npz", cfg["gauge_data"])
        if name in LABELS:
            bname = min(scored, key=lambda k: scored[k][1]["vector_rmse_ms"])
            b, p = scored[bname][1], r["metrics"]
            table.append({"name": name, "label": LABELS[name], "classical": b, "pinn": p, "classical_method": bname,
                          "solver": experiment.score(td, solver, cfg["layout"], split)})
        if r.get("heldout"):
            k, lab = r["heldout"]["cell"], r["heldout"]["label"]
            obs = inject(td, [k], [lab], train).h[test, k].astype(float)
            ok = np.isfinite(obs)
            best_cl = None
            for kname, (coefs, _) in scored.items():          # classical: better of its two surfaces
                pred = harmonics.predict(coefs[0][:, [k]], td.t_hours[test], om)[:, 0]
                e = float(np.sqrt(np.mean((pred[ok] - obs[ok]) ** 2)))
                if best_cl is None or e < best_cl[0]:
                    best_cl = (e, pred)
            loo.append({"gauge": REAL_GAUGES[lab.split(":")[1]][0], "hours": int(ok.sum()),
                        "pinn_m": r["heldout"]["rmse_m"], "classical_m": best_cl[0],
                        "solver_m": float(np.sqrt(np.mean((harmonics.predict(
                            solver[0][:, [k]], td.t_hours[test], om)[:, 0][ok] - obs[ok]) ** 2)))})
            if series is None or ok.sum() > series["ok"].sum():
                model, _ = load_model(Path(r["job"]["dir"]) / "model.pt")
                pp = harmonics.predict(experiment.pinn_coefs(model, td)[0][:, [k]], td.t_hours[test], om)[:, 0]
                series = {"gauge": loo[-1]["gauge"], "obs": obs, "pinn": pp, "classical": best_cl[1], "ok": ok}

    order = list(LABELS)
    table.sort(key=lambda row: order.index(row["name"]))
    md = ["# Real tide gauges as inputs (wider area, test period Oct-Dec 2025)", "",
          f"Wider area: {td.n_ocean:,} sea cells. Currents scored against the AMM15 model; predicting no "
          f"current at all scores {zero:.2f} m/s here. Jersey's free gauge has no data from April to October 2025.", "",
          "| Inputs | Simple classical: currents (m/s) | Grid solver: currents | PINN: currents "
          "| Simple classical: sea level (m) | Grid solver: sea level | PINN: sea level |",
          "|---|---|---|---|---|---|---|"]
    for row in table:
        ms = [row[k] for k in ("classical", "solver", "pinn")]
        md.append(f"| {row['label']} | " + " | ".join(f"{m['vector_rmse_ms']:.3f}" for m in ms) + " | "
                  + " | ".join(f"{m['h_rmse_ungauged_m']:.3f}" for m in ms) + " |")
    if any(row["classical"]["vector_rmse_ms"] > zero for row in table):
        md += ["", "Where the simple classical currents are worse than predicting no current at all, its sea-level "
               "surface (fitted through 3-4 points about 100 km apart) is too crude for its slopes to mean anything."]
    if loo:
        md += ["", "Leave one out: trained on the other two real gauges, predicting the REAL sea level of the "
               "gauge it never saw (RMS error over the test period):", "",
               "| Gauge left out | Hours compared | PINN (m) | Grid solver (m) | Simple classical (m) |", "|---|---|---|---|---|"]
        md += [f"| {x['gauge']} | {x['hours']:,} | {x['pinn_m']:.3f} | {x['solver_m']:.3f} | {x['classical_m']:.3f} |" for x in loo]
    out = experiment.OUT_DIR
    (out / f"{args.tag}.md").write_text("\n".join(md) + "\n")
    experiment.save_json({"table": table, "leave_one_out": loo, "no_current_ms": zero}, out / f"{args.tag}.json")

    # --- figure: the wider area and one week at the gauge the network never saw ---
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1, 1.5]}, constrained_layout=True)
    speed = np.percentile(np.hypot(td.u[test], td.v[test]), 99, axis=0)
    g = np.full(td.ocean.shape, np.nan); g[td.rows, td.cols] = speed
    pcm = ax[0].pcolormesh(td.lon, td.lat, g, cmap="viridis", shading="auto")
    ax[0].set_facecolor("#c8c2b4"); ax[0].set_aspect(1 / np.cos(np.deg2rad(td.lat.mean())))
    fig.colorbar(pcm, ax=ax[0], shrink=0.8, label="peak current speed, model (m/s)")
    for code, (nm, la, lo) in REAL_GAUGES.items():
        ax[0].plot(lo, la, "^", color="white", ms=9, mec="k")
        right = lo > td.lon[-1] - 0.25                      # keep labels near the right edge inside
        ax[0].annotate(nm.split(",")[0], (lo, la), xytext=(-5 if right else 5, 4), textcoords="offset points",
                       color="white", fontsize=9, ha="right" if right else "left")
    ax[0].plot(-2.528, 49.455, "*", color="#f47230", ms=13, mec="k")
    ax[0].annotate("St Peter Port (no public gauge)", (-2.528, 49.455), xytext=(5, -12), textcoords="offset points",
                   color="white", fontsize=8)
    b = REGION["box"]                                     # the main study box
    ax[0].plot([b["lon_min"], b["lon_max"], b["lon_max"], b["lon_min"], b["lon_min"]],
               [b["lat_min"], b["lat_min"], b["lat_max"], b["lat_max"], b["lat_min"]], color="white", lw=1, ls="--")
    ax[0].set_title("Real tide gauges (triangles); dashed: main study area")
    if series is not None:
        t_dt = np.datetime64(td.t0) + (td.t_hours[test] * 3600).astype("timedelta64[s]")
        ok = series["ok"]
        start = int(np.argmax(ok))
        w = slice(start, start + 24 * 7)
        ax[1].plot(t_dt[w], series["obs"][w], color="#191919", lw=2.2, label="real gauge (never shown to the methods)")
        ax[1].plot(t_dt[w], series["pinn"][w], color="#257de0", lw=1.6, label="PINN")
        ax[1].plot(t_dt[w], series["classical"][w], color="#f47230", lw=1.6, ls="--", label="classical")
        ax[1].set_ylabel("sea level (m)"); ax[1].grid(color="#e6e6e6")
        ax[1].set_title(f"{series['gauge']}: predicted from the OTHER real gauges only")
        ax[1].legend(loc="upper right", fontsize=8)
    fig.savefig(out / "figures" / f"{args.tag}.png", dpi=120)
    print("\n".join(md))


if __name__ == "__main__":
    main()
