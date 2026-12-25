# How the grid solver's settings were chosen

Only the main tide (M2) is solved, on ten gauge layouts that are NOT in the published
results table. One setting is changed at a time from the chosen ones.
Error = time-RMS vector error of the M2 current over all sea cells, in m/s.

| Setting changed | 25 random | 10 random | 5 coastal | mean of all ten |
|---|---|---|---|---|
| chosen settings | 0.216 | 0.289 | 0.440 | 0.305 |
| friction 0.0025 (the PINN's value) | 0.215 | 0.293 | 0.440 | 0.306 |
| friction 0.005 | 0.246 | 0.300 | 0.445 | 0.322 |
| mass balance at single points | 0.215 | 0.292 | 0.474 | 0.316 |
| mass balance over bigger blocks | 0.220 | 0.289 | 0.435 | 0.306 |
| mass weight / 3 | 0.219 | 0.294 | 0.433 | 0.306 |
| mass weight x 10 | 0.217 | 0.287 | 0.457 | 0.310 |
| rougher sea level allowed (weight 1) | 0.222 | 0.307 | 0.528 | 0.339 |
| smoother sea level (weight 10,000) | 0.227 | 0.298 | 0.449 | 0.315 |
| rougher currents allowed (weight 0.3) | 0.231 | 0.302 | 0.449 | 0.318 |
| smoother currents (weight 10) | 0.216 | 0.288 | 0.449 | 0.308 |
| gauges trusted much less (weight 1.7) | 0.240 | 0.304 | 0.442 | 0.320 |
