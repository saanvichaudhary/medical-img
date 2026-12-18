# Selective prediction — E6a_shen2mont_s1

tau = 0.395 chosen on validation for 90% sensitivity. n_test = 138.

| gate | AURC | full-coverage sens/spec | TPP first met at |
|---|---|---|---|
| random | 0.2401 | 48.3 / 93.8 | never |
| uncertainty | 0.1693 | 48.3 / 93.8 | never |
| anatomy | 0.2230 | 48.3 / 93.8 | never |
| both | 0.1786 | 48.3 / 93.8 | never |

## Coverage sweep (both gates)

| coverage | accuracy | sensitivity | specificity |
|---|---|---|---|
| 100% | 74.6 | 48.3 | 93.8 |
| 94% | 76.9 | 50.0 | 94.9 |
| 88% | 79.3 | 51.1 | 96.1 |
| 82% | 78.8 | 46.2 | 95.9 |
| 75% | 80.8 | 48.6 | 98.5 |
| 70% | 81.2 | 48.5 | 98.4 |
| 63% | 82.8 | 50.0 | 100.0 |
| 57% | 82.3 | 50.0 | 100.0 |
| 51% | 87.1 | 55.0 | 100.0 |
| 45% | 88.7 | 58.8 | 100.0 |
