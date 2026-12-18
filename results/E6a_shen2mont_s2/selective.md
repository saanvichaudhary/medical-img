# Selective prediction — E6a_shen2mont_s2

tau = 0.462 chosen on validation for 90% sensitivity. n_test = 138.

| gate | AURC | full-coverage sens/spec | TPP first met at |
|---|---|---|---|
| random | 0.2369 | 65.5 / 83.8 | never |
| uncertainty | 0.2004 | 65.5 / 83.8 | never |
| anatomy | 0.2348 | 65.5 / 83.8 | never |
| both | 0.2113 | 65.5 / 83.8 | never |

## Coverage sweep (both gates)

| coverage | accuracy | sensitivity | specificity |
|---|---|---|---|
| 100% | 76.1 | 65.5 | 83.8 |
| 94% | 76.2 | 65.5 | 84.0 |
| 88% | 77.7 | 68.8 | 83.6 |
| 82% | 77.0 | 68.2 | 82.6 |
| 75% | 76.0 | 68.3 | 81.0 |
| 70% | 78.1 | 73.0 | 81.4 |
| 63% | 80.5 | 78.8 | 81.5 |
| 57% | 79.7 | 77.4 | 81.2 |
| 51% | 81.4 | 81.5 | 81.4 |
| 45% | 82.3 | 83.3 | 81.6 |
