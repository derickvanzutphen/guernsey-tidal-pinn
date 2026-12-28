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
| night: rad | w_mom=0.1, w_coast=0.0, steps=6000, adapt_frac=1.0, adapt_k=1.0, adapt_c=1.0, adapt_pool=32768, adapt_every=250 | 0.283 | 0.202 | 1.57 | 1.69 | 2.87 | 2.19 |
| night: lbfgs | w_mom=0.1, w_coast=0.0, steps=6000, lbfgs_iters=50, lbfgs_colloc=8192, lbfgs_refresh=12 | 0.292 | 0.206 | 1.58 | 1.71 | 2.96 | 2.22 |
| night: balance | w_mom=0.1, w_coast=0.0, steps=6000, balance=gradnorm | 0.302 | 0.212 | 1.51 | 1.73 | 2.95 | 2.23 |
| night: multiscale (CHOSEN) | w_mom=0.1, w_coast=0.0, steps=6000, fourier_sigma2=5.0 | 0.257 | 0.184 | 1.46 | 1.66 | 2.91 | 2.18 |
| night: combo | w_mom=0.1, w_coast=0.0, steps=6000, adapt_frac=1.0, adapt_k=1.0, adapt_c=1.0, adapt_pool=32768, adapt_every=250, fourier_sigma2=5.0 | 0.258 | 0.186 | 1.42 | 1.66 | 2.82 | 2.21 |
| round 3: solver_physics | w_mom=0.1, w_coast=0.0, steps=6000, fourier_sigma2=5.0, drag=0.0035, mass_group=4, w_mass=3e-05 | 0.264 | 0.198 | 1.42 | 1.63 | 2.60 | 1.95 |
| round 3: solver_smoothness | w_mom=0.1, w_coast=0.0, steps=6000, fourier_sigma2=5.0, w_smooth_h=100.0, w_smooth_uv=0.3, w_amp=0.1 | 0.288 | 0.211 | 1.16 | 1.34 | 2.38 | 1.79 |
| round 3: trust_gauges (CHOSEN) | w_mom=0.1, w_coast=0.0, steps=6000, fourier_sigma2=5.0, w_data=10.0 | 0.237 | 0.169 | 1.49 | 1.70 | 2.95 | 2.34 |
| round 3: all_lessons | w_mom=0.1, w_coast=0.0, steps=6000, fourier_sigma2=5.0, drag=0.0035, mass_group=4, w_mass=3e-05, w_smooth_h=100.0, w_smooth_uv=0.3, w_amp=0.1, w_data=10.0 | 0.258 | 0.190 | 1.27 | 1.47 | 2.60 | 1.96 |
| round 3: lessons_plus_solver | w_mom=0.1, w_coast=0.0, steps=6000, fourier_sigma2=5.0, drag=0.0035, mass_group=4, w_mass=3e-05, w_smooth_h=100.0, w_smooth_uv=0.3, w_amp=0.1, w_data=10.0, w_prior=0.1 | 0.244 | 0.178 | 1.53 | 1.64 | 2.83 | 2.20 |
| round 3: wide_physics | w_mom=0.1, w_coast=0.0, steps=6000, fourier_sigma2=5.0, physics_region=wide, n_colloc=3000 | 0.275 | 0.195 | 1.46 | 1.66 | 2.69 | 2.24 |
| round 3: longer | w_mom=0.1, w_coast=0.0, steps=12000, fourier_sigma2=5.0 | 0.270 | 0.188 | 1.65 | 1.77 | 2.96 | 2.28 |
| round 3: combo | w_mom=0.1, w_coast=0.0, steps=6000, fourier_sigma2=5.0, w_data=10.0, drag=0.0035, mass_group=4, w_mass=3e-05, w_smooth_h=100.0, w_smooth_uv=0.3, w_amp=0.1, w_prior=0.1 | 0.244 | 0.178 | 1.53 | 1.64 | 2.83 | 2.20 |
