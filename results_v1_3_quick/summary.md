# DynaState-JEPA v1.3

Run mode **quick** on **cpu**.

| Experiment | Dataset | Variant | Slots | Slot Div (\|cos\|) | Slow rank | Fast rank | Val pred loss | Transition R@1 | Lag MAE | Graph AUC | OOD_var R² | Peak VRAM (MiB) | State Ridge (s/o/f) | H=24 Last MSE | H=24 Mean MSE | H=24 DLinear MSE | H=96 Last MSE | H=96 Mean MSE | H=96 DLinear MSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1_3_slot_scaling | traffic.csv | ci_patch_jepa | 1 | — | 7.3351 | 9.7253 | 0.7168 | 0.2500 | — | — | -0.1477 | — | — | 1.8949 | 1.8348 | 1.3935 | 5.5554 | 5.2588 | 1.3202 |
| v1_3_slot_scaling | traffic.csv | slots_1 | 1 | — | 8.1339 | 9.8310 | 0.6391 | 0.2500 | — | — | -0.0109 | — | — | 1.8893 | 2.2028 | 1.3935 | 6.3833 | 6.1714 | 1.3202 |
| v1_3_slot_scaling | traffic.csv | slots_8 | 8 | 1.0000 | 7.8385 | 10.2167 | 0.6913 | 0.2500 | — | — | -0.0818 | — | — | 1.9181 | 1.9455 | 1.3935 | 5.1994 | 4.9858 | 1.3202 |
| v1_3_slot_scaling | traffic.csv | slots_16 | 16 | 1.0000 | 8.0058 | 10.6152 | 0.7139 | 0.2500 | — | — | -0.0127 | — | — | 1.8648 | 1.9751 | 1.3935 | 5.2261 | 4.7830 | 1.3202 |
| v1_3_slot_scaling | electricity.csv | ci_patch_jepa | 1 | — | 4.6080 | 9.8242 | 0.7313 | 0.2500 | — | — | -0.2614 | — | — | 1.5205 | 1.5534 | 0.5371 | 2.6341 | 2.6598 | 0.4518 |
| v1_3_slot_scaling | electricity.csv | slots_1 | 1 | — | 4.8257 | 10.4947 | 0.6512 | 0.1875 | — | — | -0.2506 | — | — | 1.3316 | 1.3749 | 0.5371 | 3.8356 | 3.7879 | 0.4518 |
| v1_3_slot_scaling | electricity.csv | slots_8 | 8 | 1.0000 | 4.7541 | 10.7229 | 0.7421 | 0.2500 | — | — | -0.2835 | — | — | 1.4176 | 1.3970 | 0.5371 | 3.1572 | 2.9210 | 0.4518 |
| v1_3_slot_scaling | weather.csv | slots_1 | 1 | — | 2.2011 | 6.0420 | 0.6563 | 0.2500 | — | — | -0.5298 | — | — | 0.3061 | 0.3095 | 0.1907 | 0.5115 | 0.5153 | 0.2376 |
| v1_3_slot_scaling | weather.csv | slots_4 | 4 | 0.9999 | 2.2533 | 5.0557 | 0.7277 | 0.2500 | — | — | -0.6353 | — | — | 0.3036 | 0.3310 | 0.1907 | 0.5335 | 0.5205 | 0.2376 |
| v1_3_synthetic | synthetic | slots_1 | 1 | — | 1.8839 | 13.5045 | 0.6711 | 0.2500 | 4.0461 | 0.5077 | -0.0222 | — | 0.3251 / 0.0029 / -0.2592 | — | — | — | — | — | — |
| v1_3_synthetic | synthetic | slots_4 | 4 | 0.9995 | 1.9475 | 11.6439 | 0.7474 | 0.2500 | 4.2996 | 0.5053 | -0.0074 | — | 0.2974 / 0.0017 / -0.1808 | — | — | — | — | — | — |

## Synthetic State Recovery

| Experiment | Variant | Slow R² | Oscillator R² | Fast R² | Regime accuracy | Slow rank | Fast rank |
|---|---|---:|---:|---:|---:|---:|---:|
| v1_3_synthetic | slots_1 | -4.0204 | -0.3846 | -1.0672 | 0.4500 | 1.8839 | 13.5045 |
| v1_3_synthetic | slots_4 | -2.8878 | -0.6028 | -0.7605 | 0.4500 | 1.9475 | 11.6439 |
