# Selective prediction — E6a_shen2mont_s0

tau = 0.294 chosen on validation for 90% sensitivity. n_test = 138.

| gate | AURC | full-coverage sens/spec | TPP first met at |
|---|---|---|---|
| uncertainty | 0.2068 | 98.3 / 46.2 | 64% coverage (97.3/71.2) |
| anatomy | 0.3013 | 98.3 / 46.2 | never |
| both | 0.2428 | 98.3 / 46.2 | never |

## Coverage sweep (both gates)

| coverage | accuracy | sensitivity | specificity |
|---|---|---|---|
| 100% | 68.1 | 98.3 | 46.2 |
| 94% | 70.0 | 98.2 | 48.6 |
| 88% | 71.1 | 98.1 | 50.0 |
| 82% | 73.5 | 98.0 | 54.0 |
| 75% | 75.0 | 97.8 | 57.6 |
| 70% | 77.1 | 97.7 | 60.4 |
| 63% | 78.2 | 100.0 | 58.7 |
| 57% | 78.5 | 100.0 | 59.5 |
| 51% | 78.6 | 100.0 | 60.5 |
| 45% | 80.6 | 100.0 | 65.7 |
