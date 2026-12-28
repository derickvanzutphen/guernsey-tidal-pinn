# Results on an unseen year: 2026 (334 days of hourly data)

Every method was fitted on Jan-Sep 2025 sea level at the gauges only.
Reference: no current at all = 0.834 m/s; harmonic fit to the TRUE 2025 currents (upper bound) = 0.069 m/s current, 0.183 m sea level.

## Currents: error in m/s

| Gauges | Simple classical | Grid solver | PINN | PINN + grid solver (average) |
|---|---|---|---|---|
| harbours | 1.660 | 0.456 | 0.521 | 0.429 |
| random-10-s0 | 0.582 | 0.327 | 0.370 | 0.334 |
| random-25-s0 | 0.705 | 0.253 | 0.246 | 0.231 |
| random-25-s1 | 0.681 | 0.245 | 0.268 | 0.241 |
| random-25-s2 | 0.576 | 0.317 | 0.257 | 0.264 |
| random-50-s0 | 0.628 | 0.264 | 0.227 | 0.229 |

## Sea level: error in m

| Gauges | Simple classical | Grid solver | PINN | PINN + grid solver (average) |
|---|---|---|---|---|
| harbours | 0.282 | 0.234 | 0.285 | 0.240 |
| random-10-s0 | 0.197 | 0.192 | 0.194 | 0.192 |
| random-25-s0 | 0.187 | 0.186 | 0.185 | 0.185 |
| random-25-s1 | 0.187 | 0.186 | 0.186 | 0.186 |
| random-25-s2 | 0.198 | 0.188 | 0.186 | 0.186 |
| random-50-s0 | 0.192 | 0.185 | 0.185 | 0.185 |

