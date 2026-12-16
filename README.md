# Tidal currents around Guernsey from tide gauges alone

[![tests](https://github.com/derickvanzutphen/guernsey-tidal-pinn/actions/workflows/tests.yml/badge.svg)](https://github.com/derickvanzutphen/guernsey-tidal-pinn/actions/workflows/tests.yml)

**Can a handful of tide gauges, plus the physics of shallow water, tell us how fast the water
flows through the Big Russel or the Alderney Race?**

A physics-informed neural network (PINN) reconstructs depth-averaged tidal currents
everywhere in a 72 x 77 km box around the Channel Islands from **sea level at a few gauges
only**: it never sees a current measurement. Against a classical method given the same
inputs, it is more accurate on every gauge layout tested and on a whole year it never saw:
with 25 or more gauges it **roughly halves the current error**, and with just the five island
harbours it cuts it to a third.

![currents through a spring tide: ocean model vs PINN vs classical](outputs/figures/demo.gif)

**[Interactive demo](docs/index.html)**: the same spring tide with flow particles, a layout
switch and a linked hover readout (open `docs/index.html` in a browser, or see the GitHub
Pages site). **[How it works, in plain English](docs/EXPLAINED.md)**.

## Why

Tide gauges are cheap and sit in every harbour; current meters (ADCPs) are expensive and
rare. Sea level alone says nothing directly about currents, but the shallow-water equations
link the two: sea-surface slopes push the water, and water flowing in or out raises or lowers
the surface. Around the Channel Islands, with a 10 m tidal range and currents over 3 m/s,
knowing the currents matters for navigation, search and rescue, pollution response and tidal
energy.

## Set-up

* **Truth:** Copernicus Marine AMM15 (1.5 km, `NWSHELF_ANALYSISFORECAST_PHY_004_013`),
  hourly sea level and depth-averaged currents for 2025 and Jan-Nov 2026; 1,713 sea cells.
  [Checked against real tide gauges](#is-the-truth-realistic) at Jersey and Dielette.
* **Inputs:** sea level at a few "virtual gauges" (model cells), **January to September 2025**,
  plus the bathymetry. No current data at all.
* **Tests:** (1) **October to December 2025**, the future of the training period, and
  (2) **all of 2026**, a year no method ever saw. Currents are scored at every sea cell and
  hour; sea level at every cell without a gauge.
* **Gauge layouts** ([map](outputs/figures/gauge_layouts.png)): five island harbours
  (St Peter Port, Braye, Sark, Herm, Jersey's north coast), and random layouts of 10, 25
  (three different draws) and 50 gauges. Settings were tuned on one layout (25 random, A)
  only, then frozen for all the others.

## Methods

| Method | What it does |
|---|---|
| Classical: harmonics + spline + linear inversion | fits 21 tidal constituents at each gauge, interpolates them across the map (thin-plate spline or quadratic surface), then turns the sea-surface slopes into currents by solving the linearised momentum equations, constituent by constituent. The better of the two surfaces **on the test set** is reported, which flatters the baseline |
| Data-only network (ablation) | the same neural network as the PINN, trained on the gauges only |
| **PINN** | a neural field mapping position to the 21-constituent harmonic coefficients of sea level and both current components; trained on the gauges **and** on the nonlinear shallow-water equations (mass, momentum with Coriolis and quadratic bottom friction) at fresh random sea points in space and time every step |
| Harmonic oracle (reference) | harmonic fit to the TRUE currents: the best any tidal method could do |

Design choices worth knowing:
* The network outputs tidal harmonics, so time derivatives are exact and it extrapolates
  to future dates like a tide table.
* Physics is enforced at continuous positions with bilinear bathymetry, so the sea-bed
  slope enters the mass equation (unit-tested against finite differences).
* Training first fits the gauges with the output layer starting at zero, then ramps the
  physics in. Without that, the PINN collapses to the trivial solution "flat sea, no flow".

### How the settings were chosen

Every setting was tuned on **one** layout (25 random, A) and scored only on Oct-Dec 2025;
the other five layouts and the year 2026 were never looked at while tuning. All eleven runs,
including the ones that made things worse, are in [`outputs/tuning.md`](outputs/tuning.md)
(script: [`tools/tune.py`](tools/tune.py)). What they showed:

* **Momentum equation 10x stronger** than the first guess helped; 100x pulled the fit away
  from the gauges.
* **Switching off the "no flow into the coast" penalty** helped most, especially in the
  narrow Little Russel (predicted peak 0.73 -> 1.33 m/s). On a 1.5 km grid the coastline is a
  staircase, and its square corners blocked the flow along diagonal coasts.
* **Mass conservation is a balancing act.** Switching it off made things worse (0.35 m/s),
  but so did making it 10x or 100x stronger (0.38 and 0.51 m/s): see
  [A finding about the data](#a-finding-about-the-data).
* **Twice as many training steps** (6,000) left the overall error about the same but pushed
  the channel peaks much closer to the truth, so it is the final setting.
* Finer spatial detail (Fourier features with a larger scale) made it worse.

The final settings then improved **all six** layouts, not just the one they were tuned on
(Oct-Dec 2025 current error, first settings -> final: harbours 0.57 -> 0.51, 10 random
0.47 -> 0.41, 25 B 0.33 -> 0.31, 25 C 0.36 -> 0.31, 50 random 0.30 -> 0.28), and the Little
Russel peak went from about 0.2 m/s to about 1.5 m/s on every random layout.

## Results

![summary](outputs/figures/summary.png)

Current error = RMS of the velocity-vector error (m/s) over every sea cell and hour.
Predicting no current at all scores 0.81 m/s; the harmonic oracle 0.07 m/s.

| Gauges | Classical, Oct-Dec 2025 | **PINN, Oct-Dec 2025** | Classical, 2026 | **PINN, 2026** |
|---|---|---|---|---|
| 5 island harbours | 1.61 | **0.51** | 1.66 | **0.52** |
| 10 random | 0.56 | **0.41** | 0.58 | **0.42** |
| 25 random (A, tuning layout) | 0.68 | **0.29** | 0.71 | **0.30** |
| 25 random (B) | 0.66 | **0.31** | 0.68 | **0.32** |
| 25 random (C) | 0.56 | **0.31** | 0.58 | **0.32** |
| 50 random | 0.61 | **0.28** | 0.63 | **0.29** |

Training the PINN again on layout A from two other random starting points gives 0.298 and
0.289 m/s (first run 0.293): a spread of under 0.01 m/s, so the gap is not luck of the draw.

Sea level away from the gauges: PINN and classical are both at about 0.22 m (Oct-Dec 2025),
which is the floor set by weather (storm surge) that no tidal method can predict. The
data-only network, with no physics, fits the gauges but is 1.6-1.9 m wrong in between:
**the physics is what turns a few gauges into a map**.

![current maps](outputs/figures/random-25-s0_current_maps.png)

**What it still gets wrong.** Peak speeds in the channels are too low. With 25+ gauges the
PINN reaches about 80-85% of the true spring-tide peak (99th-percentile speed) in the Little
Russel and the Alderney Race, about 70% in the Big Russel and 60-70% in the Swinge. With only
the five harbour gauges, the classical method has to extrapolate to the edges of the map and
overshoots wildly (worse than predicting no current); the PINN stays sensible, but mainly by
predicting gentle currents where it has no information (30-60% of the true peaks). Full tables:
[`outputs/results.md`](outputs/results.md), [`outputs/results_2026.md`](outputs/results_2026.md);
per-layout maps, error maps, Big Russel time series and training curves in
[`outputs/figures/`](outputs/figures/).

### Is the truth realistic?

Everything above treats the AMM15 model as the truth, so `08_check_real_gauges.py` compares
its sea level with **real** tide gauges just outside the box (IOC Sea Level Monitoring
Facility, raw data, 2025):

| Gauge | Hours compared | RMS difference | Correlation | M2 amplitude, gauge / model | M2 timing |
|---|---|---|---|---|---|
| St Helier, Jersey | 3,626 | 0.25 m (tidal range up to 11.5 m) | 0.995 | 3.17 / 3.22 m | model ~8 min early |
| Dielette, France | 8,722 | 0.27 m (tidal range up to 9.6 m) | 0.993 | 2.77 / 2.74 m | model ~11 min early |

![real gauges](outputs/figures/real_gauges.png)

### A finding about the data

The AMM15 fields are interpolated from the model's native rotated grid onto a regular
latitude-longitude grid. Checking the truth itself against the equations (M2 tide, on this
grid): the **momentum** balance holds to about 6% in open water, but **mass conservation** is
violated by about 50% of the tidal rise-and-fall in open water and about 240% next to coasts.
A strongly weighted mass equation therefore pulls the PINN *away* from the truth, so it is
weighted very lightly. That is a likely reason the channel peaks are still too low: the
speed-up of water squeezed through a narrow channel is exactly what the mass equation would
teach.

## Run it

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# data (free Copernicus Marine account): see "Data" below
python 01_prepare_data.py          # check + compact the data, overview figure
python 02_run_baselines.py         # classical methods + gauge-layout map (seconds)
python 03_train_pinn.py --layout random:25:0              # ~25 min on an 8-core laptop CPU
python 03_train_pinn.py --layout random:25:0 --no-physics # ablation
python 04_evaluate.py              # outputs/results.md
python 05_make_figures.py --layout random:25:0
python 06_test_next_year.py        # score on 2026 -> outputs/results_2026.md
python 07_summary_figure.py        # outputs/figures/summary.png
python 08_check_real_gauges.py --download   # model vs real tide gauges
python 09_make_demo.py             # data for docs/index.html
python -m pytest tests             # unit tests
```

Or everything (all six layouts plus two extra network seeds, about 3.5 hours on a laptop):
`./run_all.sh` (see the comment at its top for running it in the background without the
laptop going to sleep). `python tools/tune.py` reruns a tuning experiment.

### Data

```bash
pip install copernicusmarine && copernicusmarine login
cd data
for Y in 2025 2026; do
  T=$([ $Y = 2025 ] && echo 2025-12-31T23:00:00 || echo 2026-11-30T23:00:00)
  copernicusmarine subset -i cmems_mod_nws_phy-ssh_anfc_1.5km-2D_PT1H-i -v zos \
    -x -3.0 -X -2.0 -y 49.2 -Y 49.9 -t $Y-01-01 -T $T -f amm15_sea_level_$Y.nc
  copernicusmarine subset -i cmems_mod_nws_phy-cur_anfc_1.5km-3D_PT1H-i -v ubar -v vbar \
    -x -3.0 -X -2.0 -y 49.2 -Y 49.9 -t $Y-01-01 -T $T -f amm15_currents_$Y.nc
done
copernicusmarine subset -i cmems_mod_nws_phy_anfc_1.5km_static -v deptho -v mask \
  -x -3.0 -X -2.0 -y 49.2 -Y 49.9 -f amm15_statics.nc
# model sea level at the two real gauges (for 08_check_real_gauges.py)
mkdir -p real_gauges && cd real_gauges
copernicusmarine subset -i cmems_mod_nws_phy-ssh_anfc_1.5km-2D_PT1H-i -v zos -x -2.25 -X -2.0 \
  -y 49.10 -Y 49.25 -t 2025-01-01 -T 2025-12-31T23:00:00 -f amm15_zos_2025_jersey.nc
copernicusmarine subset -i cmems_mod_nws_phy-ssh_anfc_1.5km-2D_PT1H-i -v zos -x -1.95 -X -1.78 \
  -y 49.48 -Y 49.62 -t 2025-01-01 -T 2025-12-31T23:00:00 -f amm15_zos_2025_dielette.nc
```

## Honest limitations

* The truth is a numerical model. Its sea level matches real gauges closely (above), but its
  currents have not been checked against real current meters here.
* The "gauges" are model cells, and the random ones sit in open water where no real tide
  gauge exists (a bottom-pressure sensor would be needed).
* Weather-driven sea level and currents are not tidal, so no tidal method can predict them.
* No correction for the 18.6-year lunar nodal cycle, so every method, including the oracle,
  is slightly worse in 2026.
* PINNs are hard to train (Krishnapriyan et al. 2021) and easy to oversell against weak
  baselines (McGreivy & Hakim 2024): hence a physics-based classical baseline that gets its
  best variant chosen on the test set, a frozen tuning protocol, and a whole held-out year.

## Layout

```
tidepinn/        library: data, geometry, harmonics, baselines, model, physics, train, metrics
01..09_*.py      the pipeline, in order
run_all.sh       the full experiment
tools/tune.py    the tuning experiments (log: outputs/tuning_log.jsonl, table: outputs/tuning.md)
tests/           unit tests (harmonics, interpolation, physics vs finite differences, data loading),
                 run on every push by GitHub Actions
docs/            interactive demo (index.html) and the plain-English explanation
outputs/         metrics (JSON), results tables and figures
```

## References

* Raissi, Perdikaris & Karniadakis (2019), Physics-informed neural networks, J. Comput. Phys.
* Wang, Teng & Perdikaris (2021), Gradient pathologies in PINNs, SIAM J. Sci. Comput.
* Krishnapriyan et al. (2021), Characterizing possible failure modes in PINNs, NeurIPS.
* McGreivy & Hakim (2024), Weak baselines and reporting biases in ML for fluid PDEs, Nature Machine Intelligence.
* Tancik et al. (2020), Fourier features let networks learn high-frequency functions, NeurIPS.
* Tonani et al. (2019), The impact of a new high-resolution ocean model on the Met Office North-West European Shelf forecasting system, Ocean Science.

## Data and licence

* Generated using E.U. Copernicus Marine Service Information; https://doi.org/10.48670/moi-00054
  (`NWSHELF_ANALYSISFORECAST_PHY_004_013`).
* Real tide-gauge data: IOC Sea Level Station Monitoring Facility (VLIZ / IOC-UNESCO),
  www.ioc-sealevelmonitoring.org, raw real-time data used as is.
* Code: MIT licence (see `LICENSE`).
