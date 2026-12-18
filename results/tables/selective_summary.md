# Selective prediction, aggregated over seeds

Threshold chosen on validation for 90% sensitivity. AURC: area under the risk-coverage curve, lower is better. `random` is the null gate.

| Experiment | gate | AURC (mean ± sd) | seeds meeting TPP | coverage at TPP |
|---|---|---|---|---|
| E0_none | random | 0.1736 ± 0.0202 | 2/3 | 70% |
| E0_none | uncertainty | 0.0897 ± 0.0050 | 3/3 | 80% |
| E0_none | anatomy | 0.1849 ± 0.0331 | 2/3 | 92% |
| E0_none | both | 0.1059 ± 0.0135 | 3/3 | 74% |
| E1_fixed | random | 0.2031 ± 0.0142 | 1/3 | 89% |
| E1_fixed | uncertainty | 0.1019 ± 0.0094 | 3/3 | 58% |
| E1_fixed | anatomy | 0.2106 ± 0.0022 | 0/3 | — |
| E1_fixed | both | 0.1186 ± 0.0082 | 2/3 | 45% |
| E2_adaptive | random | 0.2152 ± 0.0492 | 0/3 | — |
| E2_adaptive | uncertainty | 0.0987 ± 0.0140 | 3/3 | 68% |
| E2_adaptive | anatomy | 0.2256 ± 0.0377 | 0/3 | — |
| E2_adaptive | both | 0.1300 ± 0.0249 | 2/3 | 64% |
| E3_simam | random | 0.2026 ± 0.0318 | 1/3 | 92% |
| E3_simam | uncertainty | 0.0886 ± 0.0066 | 3/3 | 74% |
| E3_simam | anatomy | 0.2116 ± 0.0292 | 1/3 | 66% |
| E3_simam | both | 0.1098 ± 0.0213 | 3/3 | 74% |
| E3b_none_simam | random | 0.1720 ± 0.0120 | 2/3 | 78% |
| E3b_none_simam | uncertainty | 0.0808 ± 0.0090 | 3/3 | 67% |
| E3b_none_simam | anatomy | 0.1816 ± 0.0178 | 2/3 | 88% |
| E3b_none_simam | both | 0.0961 ± 0.0134 | 3/3 | 78% |
| E6a_shen2mont | random | 0.2637 ± 0.0501 | 0/3 | — |
| E6a_shen2mont | uncertainty | 0.1921 ± 0.0164 | 1/3 | 64% |
| E6a_shen2mont | anatomy | 0.2530 ± 0.0345 | 0/3 | — |
| E6a_shen2mont | both | 0.2109 ± 0.0262 | 0/3 | — |
| E6b_mont2shen | random | 0.4361 ± 0.0491 | 0/3 | — |
| E6b_mont2shen | uncertainty | 0.3859 ± 0.0607 | 0/3 | — |
| E6b_mont2shen | anatomy | 0.4095 ± 0.0273 | 0/3 | — |
| E6b_mont2shen | both | 0.3855 ± 0.0392 | 0/3 | — |
