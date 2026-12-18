# Selective prediction — E3b_none_simam_s2

tau = 0.347 chosen on validation for 90% sensitivity. n_test = 120.

| gate | AURC | full-coverage sens/spec | TPP first met at |
|---|---|---|---|
| random | 0.1968 | 84.7 / 73.8 | never |
| uncertainty | 0.0929 | 84.7 / 73.8 | 68% coverage (90.0/97.6) |
| anatomy | 0.2063 | 84.7 / 73.8 | never |
| both | 0.1140 | 84.7 / 73.8 | 60% coverage (92.7/93.5) |

## Coverage sweep (both gates)

| coverage | accuracy | sensitivity | specificity |
|---|---|---|---|
| 100% | 79.2 | 84.7 | 73.8 |
| 94% | 82.3 | 84.5 | 80.0 |
| 88% | 83.8 | 83.3 | 84.3 |
| 82% | 83.7 | 84.3 | 83.0 |
| 75% | 87.8 | 85.7 | 90.2 |
| 69% | 90.4 | 87.2 | 94.4 |
| 63% | 90.8 | 88.6 | 93.8 |
| 57% | 92.6 | 92.5 | 92.9 |
| 51% | 93.4 | 94.7 | 91.3 |
| 45% | 94.4 | 94.3 | 94.7 |
