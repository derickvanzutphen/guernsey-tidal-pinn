# Results: tidal currents from tide gauges (test period Oct-Dec 2025)

Current error = RMS of the velocity-vector error over all 1,713 ocean cells and every test hour.
Reference: predicting no current at all gives 0.813 m/s; a harmonic fit to the TRUE currents (upper bound) gives 0.066 m/s.
Sea-level error is scored on cells without a gauge.

## Currents: error in m/s

| Gauges | Simple classical | Grid solver | PINN | PINN + grid solver (average) |
|---|---|---|---|---|
| harbours | 1.609 | 0.444 | 0.507 | 0.417 |
| random-10-s0 | 0.564 | 0.319 | 0.359 | 0.325 |
| random-25-s0 | 0.683 | 0.245 | 0.237 | 0.224 |
| random-25-s1 | 0.657 | 0.238 | 0.259 | 0.233 |
| random-25-s2 | 0.559 | 0.308 | 0.247 | 0.256 |
| random-50-s0 | 0.607 | 0.257 | 0.219 | 0.222 |

## Sea level: error in m

| Gauges | Simple classical | Grid solver | PINN | PINN + grid solver (average) | Data-only network |
|---|---|---|---|---|---|
| harbours | 0.312 | 0.266 | 0.298 | 0.264 | 1.919 |
| random-10-s0 | 0.228 | 0.224 | 0.223 | 0.223 | 1.835 |
| random-25-s0 | 0.218 | 0.218 | 0.217 | 0.217 | 1.747 |
| random-25-s1 | 0.218 | 0.218 | 0.217 | 0.218 | 1.783 |
| random-25-s2 | 0.232 | 0.222 | 0.218 | 0.220 | 1.783 |
| random-50-s0 | 0.223 | 0.218 | 0.217 | 0.217 | 1.601 |

## Same layout, different random starts for the network

| Gauges | PINN current error for each network seed (m/s) | mean | spread (max-min) |
|---|---|---|---|
| random-25-s0 | 0.237, 0.234, 0.241 | 0.238 | 0.008 |
