<div align="center">

# Mapping Guernsey's tidal currents from tide gauges alone

A physics-informed neural network that works out how fast the sea is moving,<br>from nothing but how high it is at a few points.

[![tests](https://github.com/derickvanzutphen/guernsey-tidal-pinn/actions/workflows/tests.yml/badge.svg)](https://github.com/derickvanzutphen/guernsey-tidal-pinn/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-1f639a)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20only-1f639a)
[![MIT licence](https://img.shields.io/badge/licence-MIT-1f639a)](LICENSE)

**[Interactive map](https://derickvanzutphen.github.io/guernsey-tidal-pinn/)** &nbsp;|&nbsp;
**[Plain-English explanation](docs/EXPLAINED.md)** &nbsp;|&nbsp;
**[Results](#results)** &nbsp;|&nbsp;
**[Use it on your own coast](docs/ADAPT.md)**

<img src="outputs/figures/demo.gif" width="100%" alt="Animated maps of tidal currents around the Channel Islands over a spring tide: the ocean model, the neural network and the grid solver side by side">

</div>

Tide gauges sit in every harbour. Current meters are expensive and rare. This project asks whether
**a handful of tide gauges, plus the physics of shallow water, can tell us how fast the water flows** through
the Big Russel or the Alderney Race. No method here ever sees a current measurement.

| Average current error (m/s, lower is better) | Oct-Dec 2025 | All of 2026 |
|---|---|---|
| No current at all | 0.81 | 0.83 |
| Simple classical method | 0.78 | 0.81 |
| Neural network (PINN) | 0.30 | 0.31 |
| Classical grid solver | 0.30 | 0.31 |
| **Average of the network and the solver** | **0.28** | **0.29** |

<sub>Mean over six gauge layouts, from 5 harbours to 50 gauges. Neither period was used for training.</sub>

* **The neural network is far better than a simple classical method** on all six layouts.
* **A strong classical method is level with it.** The grid solver uses the same physics with no neural network and
  takes under a minute. It was built to test our own result, and it is reported because a neural network should be judged
  against a tough opponent. The solver does better with few gauges, the network with many.
* **They make different mistakes, so their plain average is the best overall.**
* It also works with [real tide-gauge records](#real-tide-gauges-as-inputs) and
  [estimates its own error](#does-it-know-where-it-is-wrong-model-risk) without seeing the answers.

Built in Guernsey by Derick van Zutphen, directing **Claude Code** (Anthropic's AI coding agent), on an
ordinary laptop with no GPU: see [how this was built](#how-this-was-built).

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
* **A wider box** (49.1-49.9 N, 3.0-1.5 W, 2,510 sea cells, 2025) that contains three **real**
  tide gauges (St Helier, Dielette, Cherbourg), for the [real-gauge experiment](#real-tide-gauges-as-inputs).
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
| Simple classical: harmonics + spline + linear inversion | fits 21 tidal constituents at each gauge, interpolates them across the map (thin-plate spline or quadratic surface), then turns the sea-surface slopes into currents by solving the linearised momentum equations, constituent by constituent. The better of the two surfaces **on the test set** is reported, which flatters the baseline |
| Data-only network (ablation) | the same neural network as the PINN, trained on the gauges only |
| **PINN** | a neural field mapping position to the 21-constituent harmonic coefficients of sea level and both current components; trained on the gauges **and** on the nonlinear shallow-water equations (mass, momentum with Coriolis and quadratic bottom friction) at fresh random sea points in space and time every step |
| **Grid solver** (strong classical method) | [`tidepinn/inverse.py`](tidepinn/inverse.py): finds the sea level and currents at every grid cell that best satisfy the gauges, the momentum equations, water conservation and smoothness **together**, one sparse linear solve per constituent. The same idea as tidal inversion software such as OTIS |
| **PINN + grid solver** | the plain average of the two, 50/50, fixed in advance (nothing fitted) |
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
the other five layouts and the year 2026 were never used to choose a setting. All runs,
including the ones that made things worse, are in [`outputs/tuning.md`](outputs/tuning.md)
(scripts: [`tools/tune.py`](tools/tune.py), [`tools/night_run.py`](tools/night_run.py)).

<details>
<summary><b>The three tuning rounds, including what failed</b></summary>

**Round 1** (by hand, one change at a time):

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
* Replacing the spatial scale of the Fourier features with a finer one made it worse.

These settings improved **all six** layouts, not just the one they were tuned on (harbours
0.57 -> 0.51 m/s, 10 random 0.47 -> 0.41, 25 B 0.33 -> 0.31, 25 C 0.36 -> 0.31, 50 random
0.30 -> 0.28), and the Little Russel peak went from about 0.2 m/s to about 1.5 m/s.

**Round 2** (overnight, four techniques from the PINN literature, with the decision rule
written into [`tools/night_run.py`](tools/night_run.py) *before* the runs: a change counts
only if it beats the seed noise of 0.008 m/s, and never if it clearly weakens the channel
peaks):

| Technique | Current error, layout A (m/s) | Verdict |
|---|---|---|
| (round 1 settings) | 0.293 | reference |
| Residual-based adaptive sampling (RAD; Wu et al. 2023) | 0.283 | helps |
| L-BFGS polish after Adam | 0.293 | no change (the polish never beat its safety check) |
| Gradient-norm loss balancing (Wang et al. 2021) | 0.302 | worse |
| **Multi-scale Fourier features** (a second, finer scale *alongside* the first) | **0.257** | **chosen** |
| Multi-scale + RAD | 0.258 | no better than multi-scale alone |

Multi-scale features then improved **all six** layouts again, including the five never used
for tuning (table below; previous settings: harbours 0.51, 10 random 0.41, 25 A/B/C
0.29/0.31/0.31, 50 random 0.28).

**Round 3** (overnight, same kind of rule, noise 0.009 m/s): ideas from the [grid solver](#results), which solves the
same problem in seconds and so was much easier to study.

| Change | Current error, layout A (m/s) | Verdict |
|---|---|---|
| (round 2 settings) | 0.257 | reference |
| **Trust the gauges 10x more** | **0.237** | **chosen** |
| All of the solver's lessons + pulled towards the solver's answer | 0.244 | helps |
| The solver's lessons together (friction, block-averaged mass, smoothness, gauges) | 0.258 | no change |
| The solver's friction + block-averaged mass balance | 0.264 | no |
| Twice as many steps (12,000) | 0.270 | worse |
| Physics on a wider map | 0.275 | worse |
| The solver's smoothness terms | 0.288 | worse |

The simplest change won. It improved **five of the six** layouts (10 random 0.38 -> 0.36, 25 A/B/C
0.26/0.28/0.29 -> 0.24/0.26/0.25, 50 random 0.25 -> 0.22), but the **5 harbours got worse** (0.48 -> 0.51). The rule
was fixed beforehand, so that stands: with very few gauges, trusting them more is not a free win.

</details>

## Results

![summary](outputs/figures/summary.png)

Current error = RMS of the velocity-vector error (m/s) over every sea cell and hour.
Predicting no current at all scores 0.81 m/s; the harmonic oracle 0.07 m/s.

Test period Oct-Dec 2025 (the lowest error of each row in bold):

| Gauges | Simple classical | Grid solver | PINN | PINN + solver |
|---|---|---|---|---|
| 5 island harbours | 1.61 | 0.44 | 0.51 | **0.42** |
| 10 random | 0.56 | **0.32** | 0.36 | 0.33 |
| 25 random (A, PINN tuning layout) | 0.68 | 0.25 | 0.24 | **0.22** |
| 25 random (B) | 0.66 | 0.24 | 0.26 | **0.23** |
| 25 random (C) | 0.56 | 0.31 | **0.25** | 0.26 |
| 50 random | 0.61 | 0.26 | **0.22** | **0.22** |

The whole of 2026, a year no method saw:

| Gauges | Simple classical | Grid solver | PINN | PINN + solver |
|---|---|---|---|---|
| 5 island harbours | 1.66 | 0.46 | 0.52 | **0.43** |
| 10 random | 0.58 | **0.33** | 0.37 | **0.33** |
| 25 random (A) | 0.71 | 0.25 | 0.25 | **0.23** |
| 25 random (B) | 0.68 | 0.25 | 0.27 | **0.24** |
| 25 random (C) | 0.58 | 0.32 | **0.26** | **0.26** |
| 50 random | 0.63 | 0.26 | **0.23** | **0.23** |

**What the grid solver changed.** Until December 2026 this README said the PINN beat "a
classical method" two- to three-fold. That was true of the simple method, which treats the
gauges, the slopes and the currents one after the other. Solving everything together, with the same physics the
PINN uses, closes the gap. So the gain came mostly from **using all the physics
at once**, not from the neural network as such. What the network adds is a second,
differently wrong opinion, which is worth 7% on average on top of the solver, and an edge where
there are many gauges (the solver is better with few).

The solver's settings were tuned on ten other gauge layouts, not in these tables
([`outputs/solver_tuning.md`](outputs/solver_tuning.md), made by `tools/tune_solver.py`; layout A
was also looked at while developing it), then frozen. Tuning used the model's true currents on
those layouts, as the PINN's tuning did on layout A.

Training the PINN again on layout A from two other random starting points gives 0.234 and
0.241 m/s (first run 0.237): a spread of under 0.01 m/s, so the gain over round 2 is not luck of the draw.

Sea level away from the gauges: with 10 or more gauges every method with physics is at about 0.22 m (Oct-Dec 2025),
which is the floor set by weather (storm surge) that no tidal method can predict. The
data-only network, with no physics, fits the gauges but is 1.6-1.9 m wrong in between:
**the physics is what turns a few gauges into a map**.

![current maps](outputs/figures/random-25-s0_current_maps.png)

**What it still gets wrong.** Peak speeds in the channels are too low. With 25+ gauges the
PINN reaches about 75-85% of the true spring-tide peak (99th-percentile speed) in the Little
Russel and the Alderney Race, and 65-77% in the Big Russel and the Swinge; the
largest errors are around Alderney and where the eastern edge of the map cuts through the
Alderney Race ([error maps](outputs/figures/random-25-s0_error_maps.png)). With only
the five harbour gauges, the simple classical method has to extrapolate to the edges of the map and
overshoots wildly (worse than predicting no current); the PINN stays sensible, but mainly by
predicting gentle currents where it has no information (40-67% of the true peaks). The grid solver gets
channel peaks closer to right on every layout. Full tables:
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

Currents cannot be checked against 2025 measurements: none are public for these waters (no
HF radar, and the tidal-energy current meters in the Alderney Race are private). Published
measured peaks do bracket the model's (the model figure is the 99th-percentile speed at one
1.5 km cell, so this is only a sanity check):

| Place | Measured | Model (AMM15) |
|---|---|---|
| Big Russel | up to 2.6 m/s, mid-channel (seabed current meter, Hicks 2012, for the States of Guernsey) | 2.37 m/s |
| The Swinge | 3.5 m/s at spring tides (Admiralty tidal stream data) | 3.30 m/s |
| Alderney Race | 3.0 m/s (south-east) to 5 m/s (north), depth-averaged (seabed current meters, Furgerot et al. 2020) | 3.47 m/s |

### A finding about the data

The AMM15 fields are interpolated from the model's native rotated grid onto a regular
latitude-longitude grid. Checking the truth itself against the equations (M2 tide, on this
grid, open water): the **momentum** balance holds to about 6%, and the **mass** balance to
about 8% of the size of its flow terms. But in the mass equation the water flowing in and the
water flowing out nearly cancel: each is about 8 times larger than the rise-and-fall they
produce, so that 8% becomes an error of about 60% in the predicted rise-and-fall (even more
next to coasts). A strongly weighted mass equation therefore pulls the PINN *away* from the
truth, so it is weighted very lightly. That is a likely reason the channel peaks are still
too low: the speed-up of water squeezed through a narrow channel is exactly what the mass
equation would teach. (An earlier version of this README called this a 50% violation of mass
conservation; measured against the size of the flow terms, that overstated it.)

## Real tide gauges as inputs

(The PINN runs in this section and the next used the round 2 settings.)

The results above use model sea level at "virtual gauges". In the wider box, three **real**
tide gauges (St Helier, Dielette, Cherbourg; IOC raw data with gaps: Jersey's free record
has nothing from April to October 2025) were used as the *only* inputs, by
[`11_real_gauges_experiment.py`](11_real_gauges_experiment.py) (currents still scored against
the model; test period Oct-Dec 2025; no current at all scores 0.83 m/s here):

| Inputs | Currents: simple classical | Currents: **grid solver** | Currents: PINN | Sea level: simple classical | Sea level: **grid solver** | Sea level: PINN |
|---|---|---|---|---|---|---|
| 3 gauges, fed model sea level (control) | 11.5 m/s | **0.46 m/s** | 0.59 m/s | 3.60 m | **0.37 m** | 0.44 m |
| 3 gauges, fed their **real** records | 11.5 m/s | **0.46 m/s** | 0.60 m/s | 3.52 m | **0.44 m** | 0.54 m |
| real records + a gauge at St Peter Port | 1.73 m/s | **0.41 m/s** | 0.55 m/s | 0.47 m | **0.30 m** | 0.36 m |

* **Real data works almost as well as model data** (currents: 0.46 vs 0.46 m/s for the solver, 0.60 vs
  0.59 for the PINN), so neither method relies on the model's own perfectly smooth sea level.
* **Here the grid solver is clearly better than the PINN.** With so few gauges, far apart, the
  physics has to do nearly all the work, and solving it directly does that better.
* With three gauges about 100 km apart, the simple classical surface is too crude for its slopes
  to mean anything (far worse than predicting no current).
* A public tide gauge at St Peter Port would help both (0.46 -> 0.41 and 0.60 -> 0.55 m/s).

**Predicting a real gauge it never saw.** Fitted to two real gauges, predicting the third
one's real record (RMS error, Oct-Dec 2025):

| Gauge left out | Grid solver | PINN | Simple classical |
|---|---|---|---|
| Dielette | **0.31 m** | **0.31 m** | 1.40 m |
| St Helier | **0.50 m** | 0.85 m | 5.27 m |
| Cherbourg (edge of the box: extrapolation) | **1.08 m** | 1.38 m | 1.39 m |

![real gauges as inputs](outputs/figures/real_gauges_experiment.png)

## Does it know where it is wrong? (model risk)

A model that is used for decisions needs an error estimate that does not depend on knowing
the answer. [`10_ensemble_uncertainty.py`](10_ensemble_uncertainty.py) trains five networks on
the harbour layout, each **without one of the five harbours**, then asks two questions:

| Check | Result | Ideal |
|---|---|---|
| Sea-level error estimated **without the answers** (each network predicts the harbour it never saw) | 0.33 m | the true error: 0.31 m |
| Where the networks disagree vs where they are wrong (rank correlation across the map) | 0.70 | 1 |
| Size of the disagreement vs the real current error | 0.43 | 1 |
| Real errors within one "spread" / within 1.96 | 22% / 44% | 68% / 95% |

* **Good:** the leave-one-gauge-out estimate of the sea-level error (0.33 m) is close to the
  truth (0.31 m), and the disagreement map points at the right places (correlation 0.70).
* **Bad:** taken at face value the disagreement is **over-confident**: the real current errors
  are about 2.3 times bigger. Any use of it as an error bar would need that calibration
  factor, checked on new data first.

![uncertainty](outputs/figures/uncertainty_harbours.png)

**Where should the next tide gauge go? An honest negative result.** Adding three coastal
gauges to the five harbours helps (current error 0.48 -> about 0.42 m/s). But the three sites
picked where the networks disagreed most about *sea level* (near Herm, Guernsey's west coast,
north-west Jersey) did slightly **worse** than two sets of three random coastal sites under
the same rules (0.436 vs 0.416 and 0.418 m/s). Sea-level disagreement is the wrong guide for
improving *currents*; a better rule would target the current spread directly.

## How this was built

**Derick** chose the question (can Guernsey's tides be mapped from a few gauges?), set the
goals and the standard to meet (beat a fair classical method, and say so honestly if not),
got the data, ran the long jobs on his laptop, and decided what is published and how it is
described. **Claude Code**, an AI coding agent, wrote essentially all of the code, tests,
figures and documents, ran the research (literature and data sources, partly with parallel
research agents), designed the experiments and ran them, in conversation with Derick over a
few days in December 2026. A first attempt with another AI model (DeepSeek) was replaced;
its physics bug is described below.

When an AI writes the code, the question is how anyone can trust the result. This project's
answer:

* **Rules before results.** The tuning protocol and every "which setting wins" decision are
  written in code *before* the runs ([`tools/night_run.py`](tools/night_run.py)): one tuning
  layout, a fixed noise threshold, frozen settings for everything else. Nobody, human or AI,
  picks winners by eye.
* **Everything is published, failures included.** All tuning runs ([`outputs/tuning.md`](outputs/tuning.md)),
  including the ones that made things worse.
* **Independent checks.** Unit tests compare the physics code with a separate
  finite-difference calculation and run on every change (GitHub Actions). The "truth" is
  itself checked against real tide gauges and published current measurements.
* **The AI's mistakes are on the record.** The DeepSeek version left the sea-bed slope out of
  the equations; Claude Code's first real-gauge comparison labelled hourly averages at the
  start of the hour instead of the middle (a 30-minute timing error, found because the model
  and the gauges disagreed on timing by more than they should). Both were caught by checks, fixed, and are written down here.
* **An audit trail.** Overnight runs
  log each decision with its reason ([`outputs/night/night.log`](outputs/night/night.log),
  reports: [round 2](outputs/night/REPORT.md), [round 3](outputs/night3/REPORT.md)); the trained models record
  the exact settings they were trained with.
* **We looked for a stronger opponent, and it won some.** The README used to compare the PINN with
  a simple classical method only. The [grid solver](#results) was written to challenge that result, matched the PINN,
  and is now in every table.
* **Claims get corrected in public.** Checking the data again showed that the "mass balance
  violated by 50%" in the first version overstated the problem; the [corrected
  explanation](#a-finding-about-the-data) says so.
* **Limits stated plainly** (below), including where the PINN still fails.

## Use it for your own coast

Any coast on the North-West European Shelf (UK, Ireland, Channel, North Sea, Brittany) needs
one JSON file with a map box and some harbours, and no code changes:
**[docs/ADAPT.md](docs/ADAPT.md)**. The worked example is the Pentland Firth in Scotland
([`regions/pentland_firth.json`](regions/pentland_firth.json)), run with the settings chosen for the
Channel Islands and **no tuning**: with 25 gauges the grid solver has a current error of 0.45 m/s, against 2.2 for
the simple method and 0.79 for no current at all. That is a harder place (peaks above 6 m/s), and
the error is clearly larger than at home, as you would expect.

## Predict any date

No account, download or training needed: the finished tide constants are in the repository.

```bash
git clone https://github.com/derickvanzutphen/guernsey-tidal-pinn
cd guernsey-tidal-pinn
pip install numpy
python predict.py 2027-03-15                   # sea level and channel currents, hour by hour
python predict.py 2027-03-15 --at 49.47 -2.52  # any spot on the map
```

Times are UTC. It predicts the tide only, not the weather, and the fastest channel currents read too
low. Do not navigate with it.

## Run it

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python 00_download.py              # the ocean-model data (free account; see "Data" below)
python 01_prepare_data.py          # check + compact the data, overview figure
python 02_run_baselines.py         # simple methods + grid solver (~40 s per layout)
python 03_train_pinn.py --layout random:25:0              # ~45-60 min on an 8-core laptop CPU
python 03_train_pinn.py --layout random:25:0 --no-physics # ablation
python 04_evaluate.py              # outputs/results.md
python 05_make_figures.py --layout random:25:0
python 06_test_next_year.py        # score on 2026 -> outputs/results_2026.md
python 07_summary_figure.py        # outputs/figures/summary.png
python 08_check_real_gauges.py --download   # model vs real tide gauges
python 09_make_demo.py             # data for docs/index.html
python 10_ensemble_uncertainty.py --members "outputs/night/ensemble/*/model.pt"   # model risk
python 11_real_gauges_experiment.py --download   # real tide gauges as inputs (wider area)
python -m pytest tests             # unit tests
```

**Overnight experiments** (tuning, real gauges, uncertainty, gauge placement, rerun, report),
one command, resumable, stops in time for a deadline: `./run_night.sh 14:30` (test it first
with `python tools/night_run.py --quick`; plan and time estimates: `--dry-run`). The whole
round 2 took about 20 hours of laptop time over two nights; keep the charger plugged in.

Or the published six-layout experiment only (plus two extra network seeds, about 8 hours):
`./run_all.sh` (see the comment at its top for running it in the background without the
laptop going to sleep). `python tools/tune.py` reruns a tuning experiment.

### Data

```bash
copernicusmarine login             # once; the tool is in requirements.txt
python 00_download.py --extra      # 2025 + 2026 for the study box, 2025 for the wider box (--print shows the commands)
python 01_prepare_data.py --data-dir data/wide --fig-dir outputs/wide    # the wider box, for 11_real_gauges_experiment.py
cd data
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
* The uncertainty estimate is over-confident by a factor of about 2.3 (above), and the
  gauge-placement rule did not beat random sites.
* PINNs are hard to train (Krishnapriyan et al. 2021) and easy to oversell against weak
  baselines (McGreivy & Hakim 2024). It happened here: against the simple method the PINN looked
  2-3 times better; against the grid solver it is level.

## Layout

```
tidepinn/        library: data, geometry, harmonics, baselines, model, physics, train, metrics
regions/         one JSON file per study region (docs/ADAPT.md)
tidepinn/inverse.py  the grid solver; tools/tune_solver.py: how its settings were chosen
00..11_*.py      the pipeline, in order (10: uncertainty and gauge placement, 11: real gauges)
run_all.sh       the full experiment
tools/tune.py    the tuning experiments (log: outputs/tuning_log.jsonl, table: outputs/tuning.md)
tools/night_run.py  the overnight experiment runner (pre-registered rules, resumable); run_night.sh starts it
tidepinn/realgauges.py  real tide gauges: download, hourly averaging, clean-up, use as inputs
tests/           unit tests (harmonics, interpolation, physics vs finite differences, data loading),
                 run on every push by GitHub Actions
docs/            the interactive map (index.html) and the plain-English explanation
tools/fetch_coastline.py  downloads a real coastline for the maps; tidepinn/coast.py draws it
outputs/         metrics (JSON), results tables and figures
```

## References

* Egbert & Erofeeva (2002), Efficient inverse modeling of barotropic ocean tides, J. Atmos. Oceanic Technol. 19, 183-204.
* Raissi, Perdikaris & Karniadakis (2019), Physics-informed neural networks, J. Comput. Phys.
* Wang, Teng & Perdikaris (2021), Understanding and mitigating gradient flow pathologies in PINNs, SIAM J. Sci. Comput.
* Krishnapriyan et al. (2021), Characterizing possible failure modes in PINNs, NeurIPS.
* McGreivy & Hakim (2024), Weak baselines and reporting biases in ML for fluid PDEs, Nature Machine Intelligence.
* Tancik et al. (2020), Fourier features let networks learn high-frequency functions, NeurIPS.
* Tonani et al. (2019), The impact of a new high-resolution ocean model on the Met Office North-West European Shelf forecasting system, Ocean Science.
* Wu et al. (2023), A comprehensive study of non-adaptive and residual-based adaptive sampling for PINNs, CMAME (arXiv:2207.10289).
* Wang et al. (2023), An expert's guide to training physics-informed neural networks (arXiv:2308.08468).
* Wang, Wang & Perdikaris (2021), On the eigenvector bias of Fourier feature networks (multi-scale features), CMAME (arXiv:2012.10047).
* Furgerot et al. (2020), One year of measurements in Alderney Race, Phil. Trans. R. Soc. A 378:20190625.
* Hicks (2012), Tidal stream measurements in the Big Russel, University of Plymouth, for the States of Guernsey (hdl:10026.2/1816).

## Data and licence

* Generated using E.U. Copernicus Marine Service Information; https://doi.org/10.48670/moi-00054
  (`NWSHELF_ANALYSISFORECAST_PHY_004_013`).
* Real tide-gauge data: IOC Sea Level Station Monitoring Facility (VLIZ / IOC-UNESCO),
  www.ioc-sealevelmonitoring.org, raw real-time data used as is.
* Coastline on the maps: © OpenStreetMap contributors, Open Database Licence (ODbL),
  www.openstreetmap.org/copyright. For drawing only; the methods and scores use the ocean model's own grid.
* Font on the demo page: Libre Franklin, SIL Open Font Licence (`docs/fonts/OFL.txt`).
* Code: MIT licence (see `LICENSE`).
