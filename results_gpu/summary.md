# DynaState-JEPA MVP

Run mode **full** on **cuda**.

| Experiment | Dataset | Variant | Val pred loss | Transition R@1 | Lag MAE | Graph AUC | OOD R² | Last MSE | Mean MSE | DLinear MSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| exp1_falsification | synthetic | mode1_naive | 0.0000 | — | — | — | -0.0110 | — | — | — |
| exp1_falsification | synthetic | mode2_naive | 0.0000 | — | — | — | -0.0160 | — | — | — |
| exp1_falsification | synthetic | vanilla_jepa | 0.1065 | 0.2500 | — | — | 0.0272 | — | — | — |
| exp1_falsification | synthetic | dynastate_mvp | 0.1014 | 0.2500 | 24.0906 | 0.4948 | 0.0380 | — | — | — |
| exp2_constraints | synthetic | ci | 0.0924 | 0.2500 | — | — | -0.0448 | — | — | — |
| exp2_constraints | synthetic | frequency_route | 0.0561 | 0.2500 | 4.1902 | 0.5024 | -0.0169 | — | — | — |
| exp2_constraints | synthetic | sharp_lag | 0.0414 | 0.2500 | 4.5080 | 0.5033 | 0.0061 | — | — | — |
| exp2_constraints | synthetic | delta_and_loo | 0.0481 | 0.2500 | 18.1410 | 0.5004 | 0.0131 | — | — | — |
| exp2_constraints | weather.csv | ci | 0.2792 | 0.2500 | — | — | 0.0220 | 0.1039 | 0.1027 | 0.1123 |
| exp2_constraints | weather.csv | frequency_route | 0.3848 | 0.2500 | — | — | 0.0516 | 0.1030 | 0.1038 | 0.1123 |
| exp2_constraints | weather.csv | sharp_lag | 0.3776 | 0.2500 | — | — | 0.0520 | 0.1058 | 0.0999 | 0.1123 |
| exp2_constraints | weather.csv | delta_and_loo | 0.3914 | 0.3750 | — | — | 0.0619 | 0.1013 | 0.1011 | 0.1123 |
| exp2_constraints | ETTh2.csv | ci | 0.2117 | 0.2500 | — | — | 0.0287 | 0.1460 | 0.1684 | 0.1225 |
| exp2_constraints | ETTh2.csv | frequency_route | 0.2193 | 0.2500 | — | — | 0.1006 | 0.1384 | 0.1441 | 0.1225 |
| exp2_constraints | ETTh2.csv | sharp_lag | 0.1347 | 0.2500 | — | — | -0.0990 | 0.1333 | 0.1509 | 0.1225 |
| exp2_constraints | ETTh2.csv | delta_and_loo | 0.2149 | 0.3125 | — | — | 0.0108 | 0.1357 | 0.1352 | 0.1225 |
| exp3_collapse | synthetic | none | 0.0695 | 0.2500 | 16.2764 | 0.4997 | -0.0798 | — | — | — |
| exp3_collapse | synthetic | all | 0.1063 | 0.2500 | 4.4022 | 0.4939 | -0.1795 | — | — | — |
| exp3_collapse | synthetic | fast_only | 0.1014 | 0.2500 | 24.0906 | 0.4948 | 0.0380 | — | — | — |
| exp3_collapse | synthetic | no_recon | 0.1185 | 0.2500 | 26.9299 | 0.4921 | 0.0212 | — | — | — |
| exp3_collapse | synthetic | sequential_batch | 0.1056 | 0.2500 | 20.2089 | 0.5051 | -0.0227 | — | — | — |
| real_data | weather.csv | ci_patch_jepa | 0.2792 | 0.2500 | — | — | 0.0220 | 0.1039 | 0.1027 | 0.1123 |
| real_data | weather.csv | dynastate_mvp | 0.5570 | 0.3438 | — | — | 0.0626 | 0.1260 | 0.1082 | 0.1123 |
| real_data | ETTh2.csv | ci_patch_jepa | 0.2117 | 0.2500 | — | — | 0.0287 | 0.1460 | 0.1684 | 0.1225 |
| real_data | ETTh2.csv | dynastate_mvp | 0.2584 | 0.2500 | — | — | 0.0604 | 0.1508 | 0.1637 | 0.1225 |
| real_data | exchange_rate.csv | ci_patch_jepa | 0.1356 | 0.2500 | — | — | -13.4470 | 0.0321 | 0.0303 | 0.0261 |
| real_data | exchange_rate.csv | dynastate_mvp | 0.4098 | 0.2500 | — | — | -14.4147 | 0.0441 | 0.0295 | 0.0261 |

## Synthetic State Recovery

| Experiment | Variant | Slow R² | Oscillator R² | Fast R² | Regime accuracy | Slow rank | Fast rank |
|---|---|---:|---:|---:|---:|---:|---:|
| exp1_falsification | mode1_naive | 0.1963 | -0.0094 | -0.0010 | 0.3895 | 1.7745 | 21.7695 |
| exp1_falsification | mode2_naive | 0.1260 | -0.0057 | -0.0073 | 0.4140 | 1.3755 | 17.3709 |
| exp1_falsification | vanilla_jepa | 0.3045 | 0.3087 | 0.0735 | 0.5158 | 7.4900 | 7.6093 |
| exp1_falsification | dynastate_mvp | -0.4275 | -0.0061 | -0.0155 | 0.3579 | 7.9204 | 31.0273 |
| exp2_constraints | ci | 0.2135 | 0.0226 | 0.0078 | 0.4211 | 9.4142 | 12.1680 |
| exp2_constraints | frequency_route | 0.0870 | -0.0108 | 0.0258 | 0.3860 | 8.7109 | 10.0178 |
| exp2_constraints | sharp_lag | -0.0888 | -0.0049 | -0.0026 | 0.3649 | 6.4690 | 8.6244 |
| exp2_constraints | delta_and_loo | -0.1309 | 0.0248 | 0.0003 | 0.3263 | 3.7962 | 3.6914 |
| exp3_collapse | none | 0.2122 | -0.0185 | 0.0226 | 0.3684 | 7.6337 | 4.6769 |
| exp3_collapse | all | 0.0058 | -0.0295 | 0.0121 | 0.3333 | 23.4612 | 33.9861 |
| exp3_collapse | fast_only | -0.4275 | -0.0061 | -0.0155 | 0.3579 | 7.9204 | 31.0273 |
| exp3_collapse | no_recon | -0.1510 | -0.0321 | -0.0759 | 0.3474 | 9.4737 | 28.1103 |
| exp3_collapse | sequential_batch | 0.2522 | 0.0006 | -0.0955 | 0.3544 | 12.1622 | 29.6838 |
