# Results: tidal currents from tide gauges (test period Oct-Dec 2025)

Current error = RMS of the velocity-vector error over all 1,713 ocean cells and every test hour.
Reference: predicting no current at all gives 0.813 m/s; a harmonic fit to the TRUE currents (upper bound) gives 0.066 m/s.
Sea-level error is scored on cells without a gauge.

| Gauges | Best classical: currents (m/s) | PINN: currents (m/s) | Best classical: sea level (m) | PINN: sea level (m) | Data-only net: sea level (m) |
|---|---|---|---|---|---|
| harbours | 1.609 | 0.509 | 0.312 | 0.288 | 1.919 |
| random-10-s0 | 0.564 | 0.413 | 0.228 | 0.226 | 1.835 |
| random-25-s0 | 0.683 | 0.293 | 0.218 | 0.217 | 1.747 |
| random-25-s1 | 0.657 | 0.314 | 0.218 | 0.218 | 1.783 |
| random-25-s2 | 0.559 | 0.310 | 0.232 | 0.220 | 1.783 |
| random-50-s0 | 0.607 | 0.277 | 0.223 | 0.218 | 1.601 |

## Same layout, different random starts for the network

| Gauges | PINN current error for each network seed (m/s) | mean | spread (max-min) |
|---|---|---|---|
| random-25-s0 | 0.293, 0.298, 0.289 | 0.293 | 0.008 |
