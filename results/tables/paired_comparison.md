# Paired comparison against `E0_none`

n = 120 test images, seeds ensembled, 4000 paired bootstrap resamples.

| vs | metric | delta | 95% CI | p |
|---|---|---|---|---|
| E1_fixed | accuracy | -2.500 | [-7.500, +2.500] | 0.478 |
| E1_fixed | F1 | -3.195 | [-9.484, +2.845] | 0.306 |
| E1_fixed | AUROC | -0.006 | [-0.031, +0.019] | 0.648 |
| E1_fixed | McNemar | fixes 4 / breaks 7 | 11 discordant | 0.549 |
| E2_adaptive | accuracy | -1.667 | [-5.833, +2.500] | 0.517 |
| E2_adaptive | F1 | -1.786 | [-6.449, +2.487] | 0.455 |
| E2_adaptive | AUROC | -0.004 | [-0.028, +0.019] | 0.747 |
| E2_adaptive | McNemar | fixes 2 / breaks 4 | 6 discordant | 0.688 |
| E3_simam | accuracy | -1.667 | [-5.833, +2.500] | 0.566 |
| E3_simam | F1 | -1.786 | [-6.402, +2.512] | 0.468 |
| E3_simam | AUROC | -0.003 | [-0.025, +0.019] | 0.841 |
| E3_simam | McNemar | fixes 2 / breaks 4 | 6 discordant | 0.688 |
| E3b_none_simam | accuracy | +0.833 | [-2.500, +4.167] | 0.806 |
| E3b_none_simam | F1 | +1.542 | [-2.302, +5.779] | 0.439 |
| E3b_none_simam | AUROC | -0.003 | [-0.012, +0.006] | 0.609 |
| E3b_none_simam | McNemar | fixes 3 / breaks 2 | 5 discordant | 1.000 |
