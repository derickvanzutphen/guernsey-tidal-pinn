# Results: tidal currents from tide gauges (test period Oct-Dec 2025)

Current error = RMS of the velocity-vector error over all 837 ocean cells and every test hour.
Reference: predicting no current at all gives 0.786 m/s; a harmonic fit to the TRUE currents (upper bound) gives 0.134 m/s.
Sea-level error is scored on cells without a gauge.

## Currents: error in m/s

| Gauges | Simple classical | Grid solver | PINN | PINN + grid solver (average) |
|---|---|---|---|---|
| random-25-s0 | 2.223 | 0.451 | – | – |

## Sea level: error in m

| Gauges | Simple classical | Grid solver | PINN | PINN + grid solver (average) | Data-only network |
|---|---|---|---|---|---|
| random-25-s0 | 0.274 | 0.294 | – | – | – |
