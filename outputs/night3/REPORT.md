# Night run report, tuning round 3

Written 2026-12-28 09:50. Progress log: `outputs/night3/night.log`.

## 1. Tuning (layout A, Oct-Dec 2025)

Rule: a change helps if the current error drops by at least 0.009 m/s (the seed noise), or stays within half that and the channel-peak score rises by 0.05; and it never counts if the peak score falls by 0.05 or more.

| Run | Current error (m/s) | Peak score (1 = perfect) | Minutes | Helps? |
|---|---|---|---|---|
| current settings | 0.257 | 0.748 | - | (reference) |
| solver_physics | 0.264 | 0.700 | 78 | no |
| solver_smoothness | 0.288 | 0.605 | 89 | no |
| trust_gauges | 0.237 | 0.772 | 78 | yes |
| all_lessons | 0.258 | 0.664 | 89 | no |
| lessons_plus_solver | 0.244 | 0.752 | 91 | yes |
| wide_physics | 0.275 | 0.738 | 112 | no |
| longer | 0.270 | 0.796 | 101 | no |
| combo | 0.244 | 0.752 | 47 | yes |

**Decision: trust_gauges** {"w_data": 10.0}

## 5. Published results

Rerun with the chosen settings and installed: see `outputs/results.md` and `outputs/results_2026.md`.
