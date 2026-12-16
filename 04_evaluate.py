#!/usr/bin/env python3
"""Step 4: score every trained model and collect one results table.

    python 04_evaluate.py

For each outputs/<layout>/ folder: merges baselines.json with scores for
pinn.pt and data_only.pt (if present), writes metrics.json, and writes the
summary table outputs/results.md. The data-only model gets no current score:
with no physics, nothing ever trains its velocity outputs.
"""

import argparse
import json

from tidepinn import data, experiment
from tidepinn.train import load_model


def best_classical(res: dict) -> tuple[str, dict]:
    """Best classical method on currents (chosen on the TEST score, which
    favours the baseline: a conservative comparison for the PINN)."""
    cands = {k: v for k, v in res.items() if k.startswith("classical")}
    name = min(cands, key=lambda k: cands[k]["vector_rmse_ms"])
    return name, cands[name]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default=experiment.DEFAULT_SPLIT)
    args = ap.parse_args()

    td = data.load()
    out = experiment.OUT_DIR
    refs = json.loads((out / "references.json").read_text())
    rows, seed_rows = [], []
    for d in sorted(p for p in out.iterdir() if (p / "baselines.json").exists()):
        res = json.loads((d / "baselines.json").read_text())
        for fname, label, currents in (("pinn.pt", "PINN (physics-informed)", True),
                                       ("data_only.pt", "data-only network (no physics)", False)):
            if (d / fname).exists():
                model, ck = load_model(d / fname)
                res[label] = experiment.score(td, experiment.pinn_coefs(model, td), ck["config"]["layout"],
                                              args.split, currents=currents)
        for f in sorted(d.glob("pinn_seed*.pt")):
            model, ck = load_model(f)
            res[f"PINN, network seed {ck['config']['seed']}"] = experiment.score(
                td, experiment.pinn_coefs(model, td), ck["config"]["layout"], args.split)
        experiment.save_json(res, d / "metrics.json")
        seeds = [v["vector_rmse_ms"] for k, v in res.items() if k.startswith("PINN") and "data-only" not in k]
        if len(seeds) > 1:
            seed_rows.append((d.name, seeds))
        bname, b = best_classical(res)
        rows.append((d.name, b, res.get("PINN (physics-informed)"), res.get("data-only network (no physics)")))
        print(f"{d.name}: best classical = {bname}")

    zero = refs["no current (u = v = 0)"]["vector_rmse_ms"]
    oracle = refs["harmonic oracle (fitted to TRUE currents; upper bound)"]
    lines = [
        "# Results: tidal currents from tide gauges (test period Oct-Dec 2025)",
        "",
        "Current error = RMS of the velocity-vector error over all 1,713 ocean cells and every test hour.",
        f"Reference: predicting no current at all gives {zero:.3f} m/s; a harmonic fit to the TRUE "
        f"currents (upper bound) gives {oracle['vector_rmse_ms']:.3f} m/s.",
        "Sea-level error is scored on cells without a gauge.",
        "",
        "| Gauges | Best classical: currents (m/s) | PINN: currents (m/s) | Best classical: sea level (m) "
        "| PINN: sea level (m) | Data-only net: sea level (m) |",
        "|---|---|---|---|---|---|",
    ]

    def fmt(m, k):
        return "–" if m is None else f"{m[k]:.3f}"

    for tag, b, p, d0 in rows:
        lines.append(f"| {tag} | {fmt(b, 'vector_rmse_ms')} | {fmt(p, 'vector_rmse_ms')} | "
                     f"{fmt(b, 'h_rmse_ungauged_m')} | {fmt(p, 'h_rmse_ungauged_m')} | {fmt(d0, 'h_rmse_ungauged_m')} |")
    if seed_rows:
        lines += ["", "## Same layout, different random starts for the network", "",
                  "| Gauges | PINN current error for each network seed (m/s) | mean | spread (max-min) |",
                  "|---|---|---|---|"]
        for tag, v in seed_rows:
            lines.append(f"| {tag} | {', '.join(f'{x:.3f}' for x in v)} | {sum(v) / len(v):.3f} | {max(v) - min(v):.3f} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
