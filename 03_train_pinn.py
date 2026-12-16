#!/usr/bin/env python3
"""Step 3: train the physics-informed model (or its data-only ablation).

    python 03_train_pinn.py --layout random:25:0
    python 03_train_pinn.py --layout random:25:0 --no-physics     # ablation
    python 03_train_pinn.py --help                                 # all settings

The model only ever sees SEA LEVEL at the gauge cells, January-September.
Writes outputs/<layout>/pinn.pt (or data_only.pt; pinn_seed<N>.pt for --seed N > 0)
plus a .history.json.
On an 8-core CPU expect roughly 0.3 s per physics step.
"""

import argparse
from dataclasses import fields

from tidepinn import data, experiment
from tidepinn.train import TrainConfig, train


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(TrainConfig):
        if f.name == "physics":
            continue
        ap.add_argument("--" + f.name.replace("_", "-"), dest=f.name, type=type(f.default), default=f.default)
    ap.add_argument("--no-physics", action="store_true", help="data-only ablation (same network, no physics)")
    args = vars(ap.parse_args())
    no_physics = args.pop("no_physics")
    cfg = TrainConfig(physics=not no_physics, **args)

    td = data.load()
    # extra network seeds (--seed 1, 2, ...) are kept alongside the main run for 04_evaluate.py
    name = "data_only.pt" if no_physics else ("pinn.pt" if cfg.seed == 0 else f"pinn_seed{cfg.seed}.pt")
    train(td, cfg, experiment.OUT_DIR / experiment.layout_tag(cfg.layout) / name)


if __name__ == "__main__":
    main()
