# Selective prediction — E3b_none_simam_s1

tau = 0.376 chosen on validation for 90% sensitivity. n_test = 120.

| gate | AURC | full-coverage sens/spec | TPP first met at |
|---|---|---|---|
| random | 0.1920 | 89.8 / 75.4 | 92% coverage (90.4/76.3) |
| uncertainty | 0.0783 | 89.8 / 75.4 | 82% coverage (91.8/87.8) |
| anatomy | 0.1646 | 89.8 / 75.4 | 86% coverage (90.7/77.6) |
| both | 0.0817 | 89.8 / 75.4 | 89% coverage (90.9/80.8) |

## Coverage sweep (both gates)

| coverage | accuracy | sensitivity | specificity |
|---|---|---|---|
| 100% | 82.5 | 89.8 | 75.4 |
| 94% | 85.8 | 89.7 | 81.8 |
| 88% | 86.7 | 90.9 | 82.0 |
| 82% | 88.8 | 90.6 | 86.7 |
| 75% | 91.1 | 94.0 | 87.5 |
| 69% | 92.8 | 95.6 | 89.5 |
| 63% | 94.7 | 95.3 | 93.9 |
| 57% | 95.6 | 94.9 | 96.6 |
| 51% | 98.4 | 97.3 | 100.0 |
| 45% | 98.1 | 97.2 | 100.0 |
