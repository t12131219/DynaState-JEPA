# DynaState-JEPA v1.2

Run mode **quick** on **cpu**.

| Experiment | Dataset | Variant | Val pred loss | Transition R@1 | Lag MAE | Graph AUC | OOD_var R² | Peak VRAM (MiB) | State Ridge (s/o/f) | H=24 Last MSE | H=24 Mean MSE | H=24 DLinear MSE | H=96 Last MSE | H=96 Mean MSE | H=96 DLinear MSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| exp3_v1_2_sigreg | synthetic | none | 0.7010 | 0.2500 | 4.1175 | 0.5070 | -0.0269 | — | 0.3145 / 0.0049 / -0.2138 | — | — | — | — | — | — |
| exp3_v1_2_sigreg | synthetic | sig_0.01 | 0.6905 | 0.3125 | 4.0084 | 0.5070 | -0.0257 | — | 0.3200 / 0.0047 / -0.2209 | — | — | — | — | — | — |
| exp3_v1_2_sigreg | synthetic | sig_0.05 | 0.6902 | 0.3125 | 3.9964 | 0.5072 | -0.0265 | — | 0.3212 / 0.0057 / -0.2199 | — | — | — | — | — | — |
| exp3_v1_2_sigreg | synthetic | sig_0.2 | 0.6911 | 0.3125 | 3.9848 | 0.5067 | -0.0266 | — | 0.3226 / 0.0062 / -0.2186 | — | — | — | — | — | — |
| exp3_v1_2_sigreg | synthetic | all_subspaces | 0.6925 | 0.2500 | 4.0705 | 0.5074 | -0.0288 | — | 0.3198 / 0.0055 / -0.2249 | — | — | — | — | — | — |
| real_v1_2_core | weather.csv | ci_patch_jepa | 0.7022 | 0.2500 | — | — | -0.5637 | — | — | 0.2678 | 0.2903 | 0.1907 | 0.5200 | 0.5038 | 0.2376 |
| real_v1_2_core | weather.csv | dynastate_v1_2 | 0.6907 | 0.3125 | — | — | -0.6168 | — | — | 0.3013 | 0.3196 | 0.1907 | 0.5033 | 0.4930 | 0.2376 |
| real_v1_2_core | ETTh1.csv | ci_patch_jepa | 0.6964 | 0.2500 | — | — | -1.8012 | — | — | 1.4007 | 1.4330 | 0.5313 | 8.8691 | 8.8082 | 0.7003 |
| real_v1_2_core | ETTh1.csv | dynastate_v1_2 | 0.6774 | 0.2500 | — | — | -1.8632 | — | — | 1.2384 | 1.4589 | 0.5313 | 8.0192 | 8.3996 | 0.7003 |
| real_v1_2_high_c | electricity.csv | ci_patch_jepa | 0.6919 | 0.2500 | — | — | -0.2539 | — | — | 1.5463 | 1.4377 | 0.5371 | 2.7869 | 2.9424 | 0.4518 |
| real_v1_2_high_c | electricity.csv | dynastate_v1_2 | 0.6375 | 0.2500 | — | — | -0.2756 | — | — | 1.2135 | 1.6407 | 0.5371 | 4.1274 | 4.2578 | 0.4518 |
| real_v1_2_high_c | traffic.csv | ci_patch_jepa | 0.6942 | 0.2500 | — | — | -0.1323 | — | — | 1.8570 | 1.8691 | 1.3935 | 4.9757 | 5.0607 | 1.3202 |
| real_v1_2_high_c | traffic.csv | dynastate_v1_2 | 0.6626 | 0.1875 | — | — | -0.1260 | — | — | 1.8797 | 1.8309 | 1.3935 | 6.3816 | 6.5236 | 1.3202 |

## Synthetic State Recovery

| Experiment | Variant | Slow R² | Oscillator R² | Fast R² | Regime accuracy | Slow rank | Fast rank |
|---|---|---:|---:|---:|---:|---:|---:|
| exp3_v1_2_sigreg | none | -39.8071 | -0.1074 | -0.4159 | 0.4500 | 1.8749 | 13.8168 |
| exp3_v1_2_sigreg | sig_0.01 | -44.2208 | -0.1355 | -0.4979 | 0.4500 | 1.8678 | 13.6674 |
| exp3_v1_2_sigreg | sig_0.05 | -46.4515 | -0.1386 | -0.3885 | 0.4500 | 1.8695 | 13.5914 |
| exp3_v1_2_sigreg | sig_0.2 | -46.1294 | -0.1586 | -0.2899 | 0.4500 | 1.8754 | 13.4068 |
| exp3_v1_2_sigreg | all_subspaces | -32.2878 | -0.1888 | -0.8730 | 0.4500 | 1.8957 | 14.0566 |
