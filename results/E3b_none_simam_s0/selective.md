# Selective prediction — E3b_none_simam_s0

tau = 0.356 chosen on validation for 90% sensitivity. n_test = 120.

| gate | AURC | full-coverage sens/spec | TPP first met at |
|---|---|---|---|
| uncertainty | 0.0712 | 89.8 / 80.3 | 52% coverage (91.4/100.0) |
| anatomy | 0.1740 | 89.8 / 80.3 | 89% coverage (91.1/78.4) |
| both | 0.0924 | 89.8 / 80.3 | 85% coverage (90.0/82.7) |

## Coverage sweep (both gates)

| coverage | accuracy | sensitivity | specificity |
|---|---|---|---|
| 100% | 85.0 | 89.8 | 80.3 |
| 94% | 85.8 | 89.3 | 82.5 |
| 88% | 85.7 | 88.5 | 83.0 |
| 82% | 88.8 | 91.8 | 85.7 |
| 75% | 90.0 | 91.1 | 88.9 |
| 69% | 91.6 | 90.9 | 92.3 |
| 63% | 94.7 | 90.5 | 100.0 |
| 57% | 94.1 | 89.5 | 100.0 |
| 51% | 93.4 | 88.9 | 100.0 |
| 45% | 94.4 | 91.2 | 100.0 |
