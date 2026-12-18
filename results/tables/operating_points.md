# Operating point analysis

Threshold chosen on validation for >= 90% sensitivity, then applied unchanged to test.
WHO TPP for TB triage: sensitivity >= 90%, specificity >= 70%.

| Experiment | argmax sens/spec | tau | test sens/spec @tau | meets TPP | ECE | Brier |
|---|---|---|---|---|---|---|
| E0_none | 79.7 / 90.2 | 0.331 | 88.1 [79.3–96.1] / 82.0 [72.1–91.1] | **no** | 0.032 | 0.106 |
| E1_fixed | 74.6 / 90.2 | 0.214 | 84.7 [75.8–93.7] / 75.4 [64.5–85.9] | **no** | 0.125 | 0.116 |
| E2_adaptive | 78.0 / 88.5 | 0.233 | 91.5 [83.6–98.1] / 68.9 [56.9–80.0] | **no** | 0.041 | 0.112 |
| E3_simam | 78.0 / 88.5 | 0.229 | 93.2 [86.4–98.5] / 70.5 [59.4–81.5] | **yes** | 0.056 | 0.111 |
| E3b_none_simam | 84.7 / 86.9 | 0.360 | 86.4 [77.2–94.5] / 78.7 [67.2–88.4] | **no** | 0.053 | 0.107 |
| E6a_shen2mont | 51.7 / 90.0 | 0.420 | 63.8 [51.0–76.4] / 86.2 [78.4–93.3] | **no** | 0.109 | 0.156 |
| E6b_mont2shen | 65.8 / 84.0 | 0.289 | 87.8 [84.2–91.2] / 49.4 [44.3–54.9] | **no** | 0.047 | 0.173 |
