# DynaState-JEPA v1.2

Run mode **full** on **cuda**.

| Experiment | Dataset | Variant | Val pred loss | Transition R@1 | Lag MAE | Graph AUC | OOD_var R² | Peak VRAM (MiB) | State Ridge (s/o/f) | H=24 Last MSE | H=24 Mean MSE | H=24 DLinear MSE | H=96 Last MSE | H=96 Mean MSE | H=96 DLinear MSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| exp3_v1_2_sigreg | synthetic | none | 0.2746 | 0.2812 | 4.3310 | 0.5149 | 0.2276 | 1338.2 | 0.5107 / 0.3580 / 0.0524 | — | — | — | — | — | — |
| exp3_v1_2_sigreg | synthetic | sig_0.01 | 0.2530 | 0.2656 | 4.3241 | 0.5175 | 0.1592 | 1345.9 | 0.4695 / 0.3764 / 0.0048 | — | — | — | — | — | — |
| exp3_v1_2_sigreg | synthetic | sig_0.05 | 0.1865 | 0.2812 | 4.2396 | 0.5166 | 0.1298 | 1345.9 | 0.2987 / 0.3793 / -0.0118 | — | — | — | — | — | — |
| exp3_v1_2_sigreg | synthetic | sig_0.2 | 0.1111 | 0.2500 | 4.1593 | 0.5045 | 0.0609 | 1345.9 | 0.3359 / 0.4460 / 0.0131 | — | — | — | — | — | — |
| exp3_v1_2_sigreg | synthetic | all_subspaces | 0.2184 | 0.2656 | 4.3175 | 0.5063 | 0.1083 | 1350.3 | 0.3013 / 0.4017 / 0.0027 | — | — | — | — | — | — |
| real_v1_2_core | weather.csv | ci_patch_jepa | 0.3180 | 0.2500 | — | — | 0.0602 | 1805.9 | — | 0.0970 | 0.0976 | 0.1133 | 0.1686 | 0.1670 | 0.1927 |
| real_v1_2_core | weather.csv | dynastate_v1_2 | 0.3551 | 0.3750 | — | — | 0.0998 | 2344.3 | — | 0.0966 | 0.0990 | 0.1133 | 0.1599 | 0.1603 | 0.1927 |
| real_v1_2_core | ETTh1.csv | ci_patch_jepa | 0.2501 | 0.2500 | — | — | -0.3035 | 625.5 | — | 0.3797 | 0.5080 | 0.3549 | 0.4812 | 0.5680 | 0.4487 |
| real_v1_2_core | ETTh1.csv | dynastate_v1_2 | 0.4884 | 0.8750 | — | — | -0.0459 | 809.8 | — | 0.3780 | 0.3985 | 0.3549 | 0.4781 | 0.5008 | 0.4487 |
| real_v1_2_high_c | electricity.csv | ci_patch_jepa | 0.2370 | 0.2500 | — | — | -0.4604 | 3020.6 | — | 0.2246 | 0.3190 | 0.1552 | 0.2660 | 0.3592 | 0.1733 |
| real_v1_2_high_c | electricity.csv | dynastate_v1_2 | 0.2688 | 0.7500 | — | — | -7.6389 | 5631.9 | — | 0.2129 | 0.2494 | 0.1552 | 0.2716 | 0.3201 | 0.1733 |
| real_v1_2_high_c | traffic.csv | ci_patch_jepa | 0.1681 | 0.2500 | — | — | -3.2230 | 4047.2 | — | 0.9122 | 1.2531 | 0.6779 | 1.0946 | 1.3001 | 0.6195 |
| real_v1_2_high_c | traffic.csv | dynastate_v1_2 | 0.2714 | 0.2500 | — | — | -5.9222 | 7542.9 | — | 1.1988 | 1.7898 | 0.6779 | 1.4095 | 1.9613 | 0.6195 |

## Synthetic State Recovery

| Experiment | Variant | Slow R² | Oscillator R² | Fast R² | Regime accuracy | Slow rank | Fast rank |
|---|---|---:|---:|---:|---:|---:|---:|
| exp3_v1_2_sigreg | none | 0.2959 | 0.3220 | -0.0404 | 0.6281 | 11.7362 | 12.8545 |
| exp3_v1_2_sigreg | sig_0.01 | 0.3314 | 0.3122 | -0.0580 | 0.6491 | 12.7714 | 15.9661 |
| exp3_v1_2_sigreg | sig_0.05 | 0.3107 | 0.4563 | 0.0290 | 0.6526 | 12.5732 | 17.4613 |
| exp3_v1_2_sigreg | sig_0.2 | 0.0909 | 0.3737 | -0.0022 | 0.6772 | 10.8928 | 24.6059 |
| exp3_v1_2_sigreg | all_subspaces | 0.1485 | 0.3023 | -0.0398 | 0.6105 | 12.9719 | 18.8182 |
