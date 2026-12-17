# DynaState-JEPA v1.1

Run mode **full** on **cuda**.

| Experiment | Dataset | Variant | Val pred loss | Transition R@1 | Lag MAE | Graph AUC | OOD_var R² | Peak VRAM (MiB) | State Ridge (s/o/f) | H=24 Last MSE | H=24 Mean MSE | H=24 DLinear MSE | H=96 Last MSE | H=96 Mean MSE | H=96 DLinear MSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| exp1_falsification | synthetic | mode1_naive | 0.0000 | — | — | — | -0.0121 | 584.0 | 0.3396 / 0.0059 / 0.0107 | — | — | — | — | — | — |
| exp1_falsification | synthetic | mode2_naive | 0.0000 | — | — | — | -0.0155 | 1054.1 | 0.3262 / -0.0003 / -0.0096 | — | — | — | — | — | — |
| exp1_falsification | synthetic | vanilla_jepa | 0.2675 | 0.2812 | — | — | 0.0370 | 1035.3 | 0.3620 / 0.2906 / 0.0471 | — | — | — | — | — | — |
| exp1_falsification | synthetic | dynastate_v1_1 | 0.0907 | 0.2500 | 3.8679 | 0.4980 | -0.0936 | 1345.9 | 0.0758 / 0.1045 / -0.0467 | — | — | — | — | — | — |
| exp2_constraints | synthetic | ci | 0.1828 | 0.2500 | — | — | 0.0315 | 1037.8 | 0.3850 / 0.2585 / 0.1297 | — | — | — | — | — | — |
| exp2_constraints | synthetic | frequency_route | 0.1248 | 0.2500 | 4.1947 | 0.4875 | 0.1012 | 1068.4 | 0.4704 / 0.4243 / 0.1415 | — | — | — | — | — | — |
| exp2_constraints | synthetic | causal_sharp_lag | 0.1013 | 0.2500 | 3.8036 | 0.5021 | 0.0913 | 1165.5 | 0.4564 / 0.3498 / 0.0809 | — | — | — | — | — | — |
| exp2_constraints | synthetic | delta_and_loo | 0.1582 | 0.2656 | 5.1599 | 0.5023 | 0.1287 | 1159.5 | 0.4775 / 0.4014 / 0.0933 | — | — | — | — | — | — |
| exp2_constraints | weather.csv | ci | 0.3180 | 0.2500 | — | — | 0.0602 | 1798.5 | — | 0.0970 | 0.0976 | 0.1133 | — | — | — |
| exp2_constraints | weather.csv | frequency_route | 0.4198 | 0.2500 | — | — | 0.0851 | 1848.8 | — | 0.0983 | 0.1017 | 0.1133 | — | — | — |
| exp2_constraints | weather.csv | causal_sharp_lag | 0.4163 | 0.2500 | — | — | 0.0914 | 2030.9 | — | 0.0984 | 0.1012 | 0.1133 | — | — | — |
| exp2_constraints | weather.csv | delta_and_loo | 0.3952 | 0.3906 | — | — | 0.1281 | 2023.4 | — | 0.0958 | 0.0987 | 0.1133 | — | — | — |
| exp2_constraints | ETTh2.csv | ci | 0.2813 | 0.2500 | — | — | -0.1814 | 616.3 | — | 0.1199 | 0.1292 | 0.1195 | — | — | — |
| exp2_constraints | ETTh2.csv | frequency_route | 0.3608 | 0.2500 | — | — | -0.3422 | 634.3 | — | 0.1222 | 0.1334 | 0.1195 | — | — | — |
| exp2_constraints | ETTh2.csv | causal_sharp_lag | 0.3455 | 0.2500 | — | — | -0.2123 | 689.8 | — | 0.1221 | 0.1337 | 0.1195 | — | — | — |
| exp2_constraints | ETTh2.csv | delta_and_loo | 0.4384 | 0.7344 | — | — | -0.0629 | 688.8 | — | 0.1172 | 0.1225 | 0.1195 | — | — | — |
| exp3_collapse | synthetic | none | 0.1817 | 0.2656 | 6.0659 | 0.5056 | 0.1640 | 1338.1 | 0.4602 / 0.3703 / 0.0442 | — | — | — | — | — | — |
| exp3_collapse | synthetic | sig_0.001 | 0.0850 | 0.2500 | 3.8576 | 0.4973 | -0.1677 | 1345.9 | -0.0871 / 0.1489 / -0.0360 | — | — | — | — | — | — |
| exp3_collapse | synthetic | sig_0.003 | 0.0907 | 0.2500 | 3.8679 | 0.4980 | -0.0936 | 1345.9 | 0.0758 / 0.1045 / -0.0467 | — | — | — | — | — | — |
| exp3_collapse | synthetic | sig_0.01 | 0.0829 | 0.2500 | 7.4605 | 0.4990 | -0.0907 | 1345.9 | 0.1063 / 0.0708 / 0.0216 | — | — | — | — | — | — |
| exp3_collapse | synthetic | sig_0.05 | 0.1252 | 0.2500 | 7.5838 | 0.5003 | -0.0620 | 1345.9 | 0.0612 / 0.1108 / -0.0190 | — | — | — | — | — | — |
| exp3_collapse | synthetic | all_subspaces | 0.0677 | 0.2344 | 2.6998 | 0.4996 | -0.1852 | 1350.7 | 0.0066 / 0.1486 / 0.0341 | — | — | — | — | — | — |
| exp3_collapse | synthetic | no_recon | 0.0901 | 0.2344 | 3.9213 | 0.4974 | -0.0545 | 1345.7 | 0.1777 / 0.1286 / 0.0104 | — | — | — | — | — | — |
| exp3_collapse | synthetic | sequential_batch | 0.0640 | 0.2500 | 4.0887 | 0.4986 | -0.0159 | 1345.9 | 0.2254 / 0.1662 / 0.0122 | — | — | — | — | — | — |
| real_data | weather.csv | ci_patch_jepa | 0.3180 | 0.2500 | — | — | 0.0602 | 1798.5 | — | 0.0970 | 0.0976 | 0.1133 | 0.1686 | 0.1670 | 0.1927 |
| real_data | weather.csv | dynastate_v1_1 | 0.3616 | 0.3594 | — | — | 0.1334 | 2334.9 | — | 0.0969 | 0.0966 | 0.1133 | 0.1603 | 0.1597 | 0.1927 |
| real_data | ETTh1.csv | ci_patch_jepa | 0.2501 | 0.2500 | — | — | -0.3035 | 616.3 | — | 0.3797 | 0.5080 | 0.3549 | 0.4812 | 0.5680 | 0.4487 |
| real_data | ETTh1.csv | dynastate_v1_1 | 0.5278 | 0.7031 | — | — | 0.0670 | 802.4 | — | 0.3821 | 0.4040 | 0.3549 | 0.4827 | 0.5003 | 0.4487 |
| real_data | ETTh2.csv | ci_patch_jepa | 0.2813 | 0.2500 | — | — | -0.1814 | 616.3 | — | 0.1199 | 0.1292 | 0.1195 | 0.1698 | 0.1766 | 0.1761 |
| real_data | ETTh2.csv | dynastate_v1_1 | 0.4835 | 0.4688 | — | — | -0.1478 | 802.4 | — | 0.1244 | 0.1306 | 0.1195 | 0.1852 | 0.1864 | 0.1761 |
| real_data | exchange_rate.csv | ci_patch_jepa | 0.1637 | 0.2500 | — | — | -15.3643 | 700.0 | — | 0.0241 | 0.0247 | 0.0259 | 0.0808 | 0.0820 | 0.0815 |
| real_data | exchange_rate.csv | dynastate_v1_1 | 0.2951 | 0.2969 | — | — | -17.7096 | 913.8 | — | 0.0245 | 0.0280 | 0.0259 | 0.0818 | 0.0871 | 0.0815 |

## Synthetic State Recovery

| Experiment | Variant | Slow R² | Oscillator R² | Fast R² | Regime accuracy | Slow rank | Fast rank |
|---|---|---:|---:|---:|---:|---:|---:|
| exp1_falsification | mode1_naive | 0.3279 | -0.0002 | -0.0049 | 0.4632 | 1.6380 | 20.7356 |
| exp1_falsification | mode2_naive | 0.3409 | -0.0007 | -0.0075 | 0.4281 | 1.3744 | 16.2072 |
| exp1_falsification | vanilla_jepa | 0.3452 | 0.4325 | 0.0905 | 0.5965 | 13.4234 | 15.2573 |
| exp1_falsification | dynastate_v1_1 | 0.2867 | 0.0058 | -0.0162 | 0.5158 | 7.9253 | 50.8096 |
| exp2_constraints | ci | 0.4744 | 0.1913 | 0.0566 | 0.5579 | 10.5151 | 12.5915 |
| exp2_constraints | frequency_route | 0.4564 | 0.2213 | 0.0086 | 0.6702 | 10.4202 | 9.5768 |
| exp2_constraints | causal_sharp_lag | 0.3712 | 0.2148 | 0.0501 | 0.6526 | 8.9000 | 9.6184 |
| exp2_constraints | delta_and_loo | 0.4295 | 0.2308 | 0.0461 | 0.6702 | 9.7702 | 11.3265 |
| exp3_collapse | none | 0.4264 | 0.3946 | 0.0000 | 0.7053 | 10.6775 | 16.4906 |
| exp3_collapse | sig_0.001 | -0.1962 | -0.0046 | -0.0133 | 0.4772 | 7.3509 | 44.1561 |
| exp3_collapse | sig_0.003 | 0.2867 | 0.0058 | -0.0162 | 0.5158 | 7.9253 | 50.8096 |
| exp3_collapse | sig_0.01 | 0.1311 | -0.0077 | -0.0093 | 0.4737 | 5.7134 | 44.2020 |
| exp3_collapse | sig_0.05 | 0.1464 | -0.0071 | -0.0093 | 0.4491 | 7.2652 | 43.8889 |
| exp3_collapse | all_subspaces | -0.0055 | -0.0013 | -0.0272 | 0.3649 | 30.2825 | 42.4705 |
| exp3_collapse | no_recon | 0.1296 | 0.0094 | -0.0320 | 0.3614 | 7.3575 | 50.5746 |
| exp3_collapse | sequential_batch | 0.1334 | 0.0068 | -0.0507 | 0.4000 | 10.7472 | 50.4740 |
