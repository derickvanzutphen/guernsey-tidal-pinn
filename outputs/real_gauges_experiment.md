# Real tide gauges as inputs (wider area, test period Oct-Dec 2025)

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
