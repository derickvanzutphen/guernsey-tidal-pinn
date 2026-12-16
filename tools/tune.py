#!/usr/bin/env python3
"""How the training settings were chosen: one run on the TUNING layout only.

    python tools/tune.py NAME '{"w_mom": 0.1, "w_coast": 0.0}'    # train + score, ~12 min
    python tools/tune.py --table                                 # rewrite outputs/tuning.md

Every run trains on layout random:25:0 (25 random gauges, "A") and is scored on
Oct-Dec 2025. Nothing else (the other five layouts, the year 2026) was ever
looked at while choosing settings. Each run appends one line to
outputs/tuning_log.jsonl; --table turns that log into outputs/tuning.md.
"""

import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tidepinn import data, experiment                      # noqa: E402
from tidepinn.train import TrainConfig, train              # noqa: E402

LOG = experiment.OUT_DIR / "tuning_log.jsonl"
TUNING_LAYOUT = "random:25:0"
# the settings every logged run started from (the original defaults); each run lists what it changed
ORIGINAL = {"w_mass": 1e-5, "w_mom": 1e-2, "w_coast": 1e-2, "steps": 3000, "fourier_sigma": 2.0}


def run(name: str, changes: dict) -> None:
    td = data.load()
    cfg = TrainConfig(**{**ORIGINAL, "layout": TUNING_LAYOUT, "log_every": 500, **changes})
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        model, _ = train(td, cfg, Path(tmp) / "model.pt")
    m = experiment.score(td, experiment.pinn_coefs(model, td), cfg.layout)
    row = {"name": name, "kw": changes, "minutes": round((time.time() - t0) / 60, 1),
           **{k: round(v, 4) for k, v in m.items() if not isinstance(v, dict)},
           "sites": {k: [round(s["peak_speed_true_ms"], 2), round(s["peak_speed_pred_ms"], 2)]
                     for k, s in m["sites"].items()}}
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row))


def table() -> None:
    rows = [json.loads(line) for line in LOG.read_text().splitlines() if line.strip()]
    sites = list(rows[0]["sites"])
    lines = [
        "# How the settings were chosen",
        "",
        f"Every run: PINN on the tuning layout only ({TUNING_LAYOUT}), scored on Oct-Dec 2025. "
        "Changes are relative to the original settings "
        + ", ".join(f"{k}={v}" for k, v in ORIGINAL.items()) + ".",
        "Current error = RMS of the velocity-vector error (m/s); peak = 99th-percentile speed (m/s).",
        "",
        "| Run | Changes | Current error | Speed error | " + " | ".join(f"{s} peak" for s in sites) + " |",
        "|---|---|---|---|" + "---|" * len(sites),
        "| (truth) | | | | " + " | ".join(f"{rows[0]['sites'][s][0]:.2f}" for s in sites) + " |",
    ]
    for r in rows:
        ch = ", ".join(f"{k}={v}" for k, v in r["kw"].items()) or "none (original settings)"
        lines.append(f"| {r['name']} | {ch} | {r['vector_rmse_ms']:.3f} | {r['speed_rmse_ms']:.3f} | "
                     + " | ".join(f"{r['sites'][s][1]:.2f}" for s in sites) + " |")
    (experiment.OUT_DIR / "tuning.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1:] == ["--table"]:
        table()
    elif len(sys.argv) == 3:
        run(sys.argv[1], json.loads(sys.argv[2]))
    else:
        sys.exit(__doc__)
