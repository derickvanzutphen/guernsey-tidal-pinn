#!/usr/bin/env bash
# Full experiment: every gauge layout, PINN + data-only ablation, then the
# tables, figures and web demo. About 3.5 hours on an 8-core laptop CPU.
#
# Leave it running while you use the computer (low priority, 6 of 8 cores,
# ~0.5 GB RAM for training, ~2 GB for scoring), and stop the laptop sleeping until it finishes:
#   nohup systemd-inhibit --what=sleep:idle nice -n 19 ./run_all.sh > outputs/run_all.log 2>&1 &
# Progress:  tail -f outputs/run_all.log      Stop:  pkill -f run_all.sh; pkill -f 03_train_pinn.py
set -euo pipefail
cd "$(dirname "$0")"
PY=./venv/bin/python
# another region (docs/ADAPT.md): TIDEPINN_REGION=regions/<yours>.json, and LAYOUTS="..." to change the list
LAYOUTS=${LAYOUTS:-"harbours random:10:0 random:25:0 random:25:1 random:25:2 random:50:0"}
THREADS=${THREADS:-6}

$PY 02_run_baselines.py --layouts $LAYOUTS
for L in $LAYOUTS; do
  echo "=== $L ($(date +%H:%M)) ==="
  $PY 03_train_pinn.py --layout "$L" --no-physics --log-every 1000 --threads "$THREADS"
  $PY 03_train_pinn.py --layout "$L" --log-every 500 --threads "$THREADS"
done
# robustness: two more random starts for the network on the tuning layout
for SEED in 1 2; do
  echo "=== random:25:0, network seed $SEED ($(date +%H:%M)) ==="
  $PY 03_train_pinn.py --layout random:25:0 --seed "$SEED" --log-every 1000 --threads "$THREADS"
done
$PY 04_evaluate.py
if [ -f data/amm15_sea_level_2026.nc ] && [ -f data/amm15_currents_2026.nc ]; then
  $PY 06_test_next_year.py --year 2026
fi
for L in $LAYOUTS; do $PY 05_make_figures.py --layout "$L"; done
$PY 07_summary_figure.py
$PY 09_make_demo.py
echo "done $(date +%H:%M): see outputs/results.md, outputs/results_2026.md and outputs/figures/"
