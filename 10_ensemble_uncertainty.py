#!/usr/bin/env python3
"""Step 10: how sure is the PINN? (model risk)

    python 10_ensemble_uncertainty.py --members "outputs/night/ensemble/*/model.pt" \\
        --base-layout harbours --tag harbours

The members are networks each trained WITHOUT one of the gauges (made by
tools/night_run.py). Together they give:
  1. a map of where the networks disagree (the "spread");
  2. a calibration check: does the spread predict where the real error is?
     (spread-to-error ratio ~1, error within +-1 spread ~68% of the time, ...);
  3. an error estimate that needs NO answer sheet: each network predicts the gauge
     it never saw (leave-one-gauge-out cross-validation), compared with the true error;
  4. where three new coastal tide gauges would help most: the coastal sea cells with
     the largest sea-level spread, at least 6 km from existing gauges and 8 km apart
     (not on the edge of the map), plus two random sets of coastal sites under the
     same rules, as controls.

Writes outputs/uncertainty_<tag>.{json,md} and outputs/figures/uncertainty_<tag>.png.
"""

import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tidepinn import experiment, harmonics
from tidepinn.geometry import Domain, distance_to_land, gauge_layout
from tidepinn.train import load_model

PLACES = {"Guernsey": (49.45, -2.58), "Alderney": (49.71, -2.20), "Sark": (49.43, -2.36),
          "Herm": (49.47, -2.45), "Jersey": (49.22, -2.13), "Cotentin (France)": (49.60, -1.85)}


def spearman(a, b) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def near(lat, lon) -> str:
    return min(PLACES, key=lambda p: (PLACES[p][0] - lat) ** 2 + ((PLACES[p][1] - lon) * 0.65) ** 2)


MIN_FROM_GAUGES_KM, MIN_APART_KM = 6.0, 8.0


def pick_sites(order, x, y, n=3, sep_km=MIN_APART_KM):
    chosen = []
    for k in order:
        if all(np.hypot(x[k] - x[j], y[k] - y[j]) >= sep_km for j in chosen):
            chosen.append(int(k))
        if len(chosen) == n:
            break
    return chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--members", required=True, help="glob of model checkpoints")
    ap.add_argument("--base-layout", default="harbours", help="the full gauge layout the members leave one out of")
    ap.add_argument("--tag", default="harbours")
    ap.add_argument("--full-result", help="result.json of a network trained on ALL the gauges with the same "
                    "settings (default: the published outputs/<layout>/metrics.json)")
    args = ap.parse_args()

    paths = sorted(glob.glob(args.members))
    if len(paths) < 2:
        raise SystemExit(f"need at least 2 members, found {len(paths)}")
    loaded = [load_model(p) for p in paths]
    cfg0 = loaded[0][1]["config"]
    td = experiment.load_region(cfg0.get("region", "channel"))
    train, test = td.time_split(cfg0["split"])
    om, t = harmonics.omegas_rad_per_hour(), td.t_hours[test]
    H, U, V, heldout = [], [], [], []
    g_full, lab_full = gauge_layout(td, args.base_layout)
    for model, ck in loaded:
        c = experiment.pinn_coefs(model, td)
        H.append(harmonics.predict(c[0], t, om).astype(np.float32))
        U.append(harmonics.predict(c[1], t, om).astype(np.float32))
        V.append(harmonics.predict(c[2], t, om).astype(np.float32))
        g_in = set(int(i) for i in gauge_layout(td, ck["config"]["layout"])[0])
        out = [(int(g), lab) for g, lab in zip(g_full, lab_full) if int(g) not in g_in]
        for k, lab in out:                                # leave-one-out skill at the unseen gauge
            heldout.append({"gauge": lab, "rmse_m": float(np.sqrt(np.mean((H[-1][:, k] - td.h[test, k]) ** 2)))})
    H, U, V = np.stack(H), np.stack(U), np.stack(V)
    M = len(paths)
    infl = np.sqrt((M + 1) / M)                           # finite-ensemble correction
    mh, mu, mv = H.mean(0), U.mean(0), V.mean(0)
    sh, su, sv = H.std(0, ddof=1) * infl, U.std(0, ddof=1) * infl, V.std(0, ddof=1) * infl
    dh, du, dv = mh - td.h[test], mu - td.u[test], mv - td.v[test]

    err_cell = np.sqrt(np.mean(du ** 2 + dv ** 2, axis=0))
    spr_cell = np.sqrt(np.mean(su ** 2 + sv ** 2, axis=0))
    z = np.concatenate([(du / np.maximum(su, 1e-6)).ravel(), (dv / np.maximum(sv, 1e-6)).ravel()])
    ungauged = np.setdiff1d(np.arange(td.n_ocean), g_full)
    cur = {
        "ensemble_mean_current_error_ms": float(np.sqrt(np.mean(du ** 2 + dv ** 2))),
        "spread_ms": float(np.sqrt(np.mean(su ** 2 + sv ** 2))),
        "spread_to_error_ratio": float(np.sqrt(np.mean(su ** 2 + sv ** 2)) / np.sqrt(np.mean(du ** 2 + dv ** 2))),
        "spearman_spread_vs_error_across_map": spearman(spr_cell, err_cell),
        "within_1_spread": float(np.mean(np.abs(z) <= 1.0)),
        "within_1.96_spread": float(np.mean(np.abs(z) <= 1.96)),
        "z_std": float(np.std(z)),
    }
    cv = float(np.sqrt(np.mean([h["rmse_m"] ** 2 for h in heldout])))
    true_h = float(np.sqrt(np.mean(dh[:, ungauged] ** 2)))
    full_true_h = None
    full_ck = Path("outputs") / experiment.layout_tag(args.base_layout) / "metrics.json"
    if args.full_result and Path(args.full_result).exists():
        full_true_h = json.loads(Path(args.full_result).read_text())["metrics"]["h_rmse_ungauged_m"]
    elif cfg0.get("region", "channel") == "channel" and full_ck.exists():
        full_true_h = json.loads(full_ck.read_text())["PINN (physics-informed)"]["h_rmse_ungauged_m"]

    # --- where would three new coastal gauges help most? ---
    lat, lon = td.cell_latlon()
    x, y = Domain.from_data(td).metric_km(lat, lon)
    sh_cell = np.sqrt(np.mean(sh ** 2, axis=0))
    d_gauge = np.min(np.hypot(x[:, None] - x[g_full][None], y[:, None] - y[g_full][None]), axis=1)
    coastal = distance_to_land(td)[td.rows, td.cols] == 1
    ny, nx = td.ocean.shape                               # not on the artificial edge of the map
    inside = (td.rows >= 2) & (td.rows <= ny - 3) & (td.cols >= 2) & (td.cols <= nx - 3)
    cand = np.flatnonzero(coastal & inside & (d_gauge >= MIN_FROM_GAUGES_KM))
    chosen = pick_sites(cand[np.argsort(-sh_cell[cand])], x, y)
    rng = np.random.default_rng(0)
    randoms = [pick_sites(rng.permutation(cand), x, y, n=len(chosen)) for _ in range(2)]   # same count
    as_pts = lambda ks: [[float(lat[k]), float(lon[k])] for k in ks]          # noqa: E731
    placement = {"chosen": as_pts(chosen), "random": [as_pts(r) for r in randoms],
                 "chosen_near": [near(lat[k], lon[k]) for k in chosen],
                 "rule": f"coastal sea cells away from the map edge, >= {MIN_FROM_GAUGES_KM:g} km from existing "
                         f"gauges, >= {MIN_APART_KM:g} km apart"}

    res = {"members": paths, "n_members": M, "currents": cur, "heldout": heldout,
           "cross_validation_sea_level_error_m": cv, "true_sea_level_error_ensemble_mean_m": true_h,
           "true_sea_level_error_full_layout_m": full_true_h, "placement": placement}
    out = Path("outputs")
    experiment.save_json(res, out / f"uncertainty_{args.tag}.json")

    md = [f"# Uncertainty: {M} networks, each trained without one {args.base_layout} gauge", "",
          "| Check | Value | Good would be |", "|---|---|---|",
          f"| Spread-to-error ratio (currents) | {cur['spread_to_error_ratio']:.2f} | about 1 (below 1 = over-confident) |",
          f"| Rank correlation, spread vs error across the map | {cur['spearman_spread_vs_error_across_map']:.2f} | close to 1 |",
          f"| Errors within 1 spread | {100 * cur['within_1_spread']:.0f}% | 68% |",
          f"| Errors within 1.96 spreads | {100 * cur['within_1.96_spread']:.0f}% | 95% |",
          f"| Sea-level error estimated WITHOUT the truth (leave-one-gauge-out) | {cv:.3f} m | close to the true error |",
          f"| True sea-level error away from gauges (ensemble mean) | {true_h:.3f} m | |"]
    if full_true_h is not None:
        md.append(f"| True sea-level error, network using all {len(g_full)} gauges | {full_true_h:.3f} m | |")
    md += ["", "Suggested new coastal gauges (largest sea-level spread; " + placement["rule"] + "): "
           + "; ".join(f"{la:.3f} N {abs(lo):.3f} W (near {n})" for (la, lo), n in zip(placement["chosen"], placement["chosen_near"])), ""]
    (out / f"uncertainty_{args.tag}.md").write_text("\n".join(md) + "\n")

    # --- figure ---
    def grid(v):
        g = np.full(td.ocean.shape, np.nan); g[td.rows, td.cols] = v; return g
    vmax = float(np.nanpercentile(np.concatenate([err_cell, spr_cell]), 99))
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.4), constrained_layout=True)
    for a, v, title in ((ax[0], err_cell, "Real error of the ensemble mean"),
                        (ax[1], spr_cell, "Spread: how much the networks disagree")):
        pcm = a.pcolormesh(td.lon, td.lat, grid(v), cmap="viridis", vmin=0, vmax=vmax, shading="auto")
        a.set_facecolor("#c8c2b4"); a.set_aspect(1 / np.cos(np.deg2rad(td.lat.mean()))); a.set_title(title)
        la, lo = td.cell_latlon(g_full)
        a.plot(lo, la, "w^", ms=7, mec="k", label="existing gauges")
    fig.colorbar(pcm, ax=ax[:2], shrink=0.8, label="current, RMS over the test period (m/s)")
    pl = np.array(placement["chosen"])
    ax[1].plot(pl[:, 1], pl[:, 0], "*", color="#f47230", ms=15, mec="k", label="suggested new gauges")
    ax[1].legend(loc="lower left", fontsize=8)
    ax[2].scatter(spr_cell, err_cell, s=6, color="#257de0", alpha=0.5)
    lim = max(vmax, 0.05)
    ax[2].plot([0, lim], [0, lim], color="#666666", lw=1, ls="--")
    ax[2].set_xlim(0, lim); ax[2].set_ylim(0, lim)
    ax[2].set_xlabel("spread (m/s)"); ax[2].set_ylabel("real error (m/s)")
    ax[2].set_title(f"One dot per sea cell: rank correlation {cur['spearman_spread_vs_error_across_map']:.2f}")
    ax[2].grid(color="#e6e6e6")
    fig.suptitle(f"Does the PINN know where it is wrong? {M} networks, each trained without one gauge "
                 f"(test period Oct-Dec 2025). Dashed line: spread = error.")
    fig.savefig(out / "figures" / f"uncertainty_{args.tag}.png", dpi=120)
    print("\n".join(md))


if __name__ == "__main__":
    main()
