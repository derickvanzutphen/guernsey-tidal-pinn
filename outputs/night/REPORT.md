# Night run report

Written 2026-12-23 06:25. Progress log: `outputs/night/night.log`.

## 1. Tuning (layout A, Oct-Dec 2025)

Rule: a change helps if the current error drops by at least 0.008 m/s (the seed noise), or stays within half that and the channel-peak score rises by 0.05; and it never counts if the peak score falls by 0.05 or more.

| Run | Current error (m/s) | Peak score (1 = perfect) | Minutes | Helps? |
|---|---|---|---|---|
| current settings | 0.293 | 0.776 | ~23 | (reference) |
| rad | 0.283 | 0.764 | 40 | yes |
| lbfgs | 0.293 | 0.776 | 68 | no |
| balance | 0.302 | 0.770 | 40 | no |
| multiscale | 0.257 | 0.748 | 45 | yes |
| combo | 0.258 | 0.739 | 43 | yes |

**Decision: multiscale** {"fourier_sigma2": 5.0}

## 2. Real tide gauges

Wider area: 2,510 sea cells. Currents scored against the AMM15 model; predicting no current at all scores 0.83 m/s here. Jersey's free gauge has no data from April to October 2025.

| Inputs | Classical: currents (m/s) | PINN: currents (m/s) | Classical: sea level (m) | PINN: sea level (m) |
|---|---|---|---|---|
| 3 real gauges, fed MODEL sea level (control) | 11.477 | 0.587 | 3.597 | 0.436 |
| 3 real gauges, fed REAL sea level | 11.455 | 0.595 | 3.521 | 0.538 |
| 3 real gauges (real) + virtual St Peter Port | 1.734 | 0.550 | 0.466 | 0.360 |

Where the classical currents are worse than predicting no current at all, its sea-level surface (fitted through 3-4 points about 100 km apart) is too crude for its slopes to mean anything.

Leave one out: trained on the other two real gauges, predicting the REAL sea level of the gauge it never saw (RMS error over the test period):

| Gauge left out | Hours compared | PINN (m) | Classical (m) |
|---|---|---|---|
| St Helier, Jersey | 1,480 | 0.851 | 5.273 |
| Dielette, France | 2,193 | 0.314 | 1.395 |
| Cherbourg, France | 2,061 | 1.381 | 1.387 |

## 3. Uncertainty (model risk)

| Check | Value | Good would be |
|---|---|---|
| Spread-to-error ratio (currents) | 0.43 | about 1 (below 1 = over-confident) |
| Rank correlation, spread vs error across the map | 0.70 | close to 1 |
| Errors within 1 spread | 22% | 68% |
| Errors within 1.96 spreads | 44% | 95% |
| Sea-level error estimated WITHOUT the truth (leave-one-gauge-out) | 0.332 m | close to the true error |
| True sea-level error away from gauges (ensemble mean) | 0.306 m | |
| True sea-level error, network using all 5 gauges | 0.284 m | |

Suggested new coastal gauges (largest sea-level spread; coastal sea cells away from the map edge, >= 6 km from existing gauges, >= 8 km apart): 49.514 N 2.515 W (near Herm); 49.473 N 2.636 W (near Guernsey); 49.257 N 2.212 W (near Jersey)

## 4. Where to put new tide gauges

| Layout | Current error (m/s) | Sea level error (m) |
|---|---|---|
| 5 harbours only (same settings) | 0.480 | 0.284 |
| harbours plus chosen | 0.436 | 0.241 |
| harbours plus random a | 0.416 | 0.237 |
| harbours plus random b | 0.418 | 0.243 |

## 5. Published results

Rerun with the chosen settings and installed: see `outputs/results.md` and `outputs/results_2026.md`.
