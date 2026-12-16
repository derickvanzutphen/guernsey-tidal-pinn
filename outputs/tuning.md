# How the settings were chosen

Every run: PINN on the tuning layout only (random:25:0), scored on Oct-Dec 2025. Changes are relative to the original settings w_mass=1e-05, w_mom=0.01, w_coast=0.01, steps=3000, fourier_sigma=2.0.
Current error = RMS of the velocity-vector error (m/s); peak = 99th-percentile speed (m/s).

| Run | Changes | Current error | Speed error | Little Russel peak | Big Russel peak | Alderney Race peak | The Swinge peak |
|---|---|---|---|---|---|---|---|
| (truth) | | | | 1.84 | 2.37 | 3.47 | 3.30 |
| original | none (original settings) | 0.317 | 0.248 | 0.28 | 1.73 | 2.78 | 2.04 |
| mom x10 | w_mom=0.1 | 0.306 | 0.231 | 0.73 | 1.49 | 2.70 | 1.93 |
| mom x100 | w_mom=1.0 | 0.366 | 0.282 | 0.73 | 1.07 | 1.85 | 1.28 |
| mom x10, no coast | w_mom=0.1, w_coast=0.0 | 0.288 | 0.206 | 1.33 | 1.57 | 2.81 | 2.06 |
| mom x10, no mass | w_mom=0.1, w_mass=0.0 | 0.352 | 0.262 | 0.44 | 0.97 | 2.47 | 1.50 |
| mom x10, mass x100 offshore | w_mom=0.1, w_mass=0.001, mass_min_coast_dist=4 | 0.510 | 0.428 | 0.36 | 1.19 | 1.56 | 0.94 |
| mom x10, Fourier sigma 4 | w_mom=0.1, fourier_sigma=4.0 | 0.341 | 0.263 | 0.47 | 1.15 | 2.01 | 1.50 |
| mom x10, no coast, mass x10 | w_mom=0.1, w_coast=0.0, w_mass=0.0001 | 0.381 | 0.277 | 1.22 | 1.49 | 2.48 | 1.79 |
| mom x10, no coast, 6000 steps (CHOSEN) | w_mom=0.1, w_coast=0.0, steps=6000 | 0.292 | 0.206 | 1.58 | 1.71 | 2.96 | 2.22 |
| mom x30, no coast | w_mom=0.3, w_coast=0.0 | 0.295 | 0.215 | 1.27 | 1.43 | 2.55 | 1.91 |
| mom x3, no coast | w_mom=0.03, w_coast=0.0 | 0.289 | 0.206 | 1.31 | 1.66 | 2.84 | 2.15 |
