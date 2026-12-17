# DynaState-JEPA v1.1

Run mode **quick** on **cpu**.

| Experiment | Dataset | Variant | Val pred loss | Transition R@1 | Lag MAE | Graph AUC | OOD_var R² | Peak VRAM (MiB) | State Ridge (s/o/f) | H=24 Last MSE | H=24 Mean MSE | H=24 DLinear MSE | H=96 Last MSE | H=96 Mean MSE | H=96 DLinear MSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| exp1_falsification | synthetic | mode1_naive | 0.0094 | — | — | — | -0.0308 | — | 0.3246 / -0.0112 / -0.2415 | — | — | — | — | — | — |
| exp1_falsification | synthetic | mode2_naive | 0.0135 | — | — | — | -0.0305 | — | 0.3220 / -0.0134 / -0.2412 | — | — | — | — | — | — |
| exp1_falsification | synthetic | vanilla_jepa | 0.7085 | 0.1875 | — | — | -0.0285 | — | 0.3201 / -0.0039 / -0.2511 | — | — | — | — | — | — |
| exp1_falsification | synthetic | dynastate_v1_1 | 0.6757 | 0.3125 | 3.9107 | 0.4709 | -0.0351 | — | 0.3869 / 0.0291 / -0.2978 | — | — | — | — | — | — |
| exp2_constraints | synthetic | ci | 0.6947 | 0.2500 | — | — | -0.0258 | — | 0.3280 / 0.0012 / -0.2415 | — | — | — | — | — | — |
| exp2_constraints | synthetic | frequency_route | 0.7483 | 0.2500 | 3.9825 | 0.4772 | -0.0025 | — | 0.2967 / 0.0199 / -0.1611 | — | — | — | — | — | — |
| exp2_constraints | synthetic | causal_sharp_lag | 0.6823 | 0.2500 | 3.4244 | 0.4838 | -0.0522 | — | 0.3685 / 0.0112 / -0.3296 | — | — | — | — | — | — |
| exp2_constraints | synthetic | delta_and_loo | 0.6726 | 0.2500 | 2.8065 | 0.4724 | -0.0377 | — | 0.3786 / -0.0022 / -0.3225 | — | — | — | — | — | — |
| exp2_constraints | weather.csv | ci | 0.7022 | 0.2500 | — | — | -0.5637 | — | — | 0.2678 | 0.2903 | 0.1907 | — | — | — |
| exp2_constraints | weather.csv | frequency_route | 0.7589 | 0.2500 | — | — | -0.5175 | — | — | 0.2758 | 0.3130 | 0.1907 | — | — | — |
| exp2_constraints | weather.csv | causal_sharp_lag | 0.7045 | 0.2500 | — | — | -0.6442 | — | — | 0.2909 | 0.3229 | 0.1907 | — | — | — |
| exp2_constraints | weather.csv | delta_and_loo | 0.6962 | 0.2500 | — | — | -0.6388 | — | — | 0.2787 | 0.3258 | 0.1907 | — | — | — |
| exp2_constraints | ETTh2.csv | ci | 0.7052 | 0.2500 | — | — | 0.0718 | — | — | 0.3907 | 0.4258 | 0.1743 | — | — | — |
| exp2_constraints | ETTh2.csv | frequency_route | 0.7527 | 0.2500 | — | — | 0.0534 | — | — | 0.3777 | 0.3913 | 0.1743 | — | — | — |
| exp2_constraints | ETTh2.csv | causal_sharp_lag | 0.6818 | 0.2500 | — | — | 0.0247 | — | — | 0.4468 | 0.3896 | 0.1743 | — | — | — |
| exp2_constraints | ETTh2.csv | delta_and_loo | 0.6798 | 0.2500 | — | — | 0.0022 | — | — | 0.4356 | 0.4200 | 0.1743 | — | — | — |
| exp3_collapse | synthetic | none | 0.6792 | 0.2500 | 3.8128 | 0.4694 | -0.0428 | — | 0.3726 / 0.0214 / -0.3003 | — | — | — | — | — | — |
| exp3_collapse | synthetic | sig_0.001 | 0.6756 | 0.3750 | 3.9873 | 0.4713 | -0.0351 | — | 0.3885 / 0.0296 / -0.2993 | — | — | — | — | — | — |
| exp3_collapse | synthetic | sig_0.003 | 0.6757 | 0.3125 | 3.9107 | 0.4709 | -0.0351 | — | 0.3869 / 0.0291 / -0.2978 | — | — | — | — | — | — |
| exp3_collapse | synthetic | sig_0.01 | 0.6764 | 0.3750 | 3.6599 | 0.4724 | -0.0344 | — | 0.3844 / 0.0287 / -0.2930 | — | — | — | — | — | — |
| exp3_collapse | synthetic | sig_0.05 | 0.6770 | 0.2500 | 2.7139 | 0.4702 | -0.0469 | — | 0.3771 / 0.0015 / -0.2951 | — | — | — | — | — | — |
| exp3_collapse | synthetic | all_subspaces | 0.6714 | 0.2500 | 2.8429 | 0.4726 | -0.0540 | — | 0.3726 / 0.0004 / -0.2949 | — | — | — | — | — | — |
| exp3_collapse | synthetic | no_recon | 0.6729 | 0.2500 | 3.9197 | 0.4697 | -0.0404 | — | 0.3849 / 0.0275 / -0.3120 | — | — | — | — | — | — |
| exp3_collapse | synthetic | sequential_batch | 0.6799 | 0.3125 | 2.8147 | 0.4711 | -0.0498 | — | 0.3829 / 0.0114 / -0.2958 | — | — | — | — | — | — |
| real_data | weather.csv | ci_patch_jepa | 0.7022 | 0.2500 | — | — | -0.5637 | — | — | 0.2678 | 0.2903 | 0.1907 | 0.5200 | 0.5038 | 0.2376 |
| real_data | weather.csv | dynastate_v1_1 | 0.7149 | 0.2500 | — | — | -0.6211 | — | — | 0.2846 | 0.2871 | 0.1907 | 0.5137 | 0.5141 | 0.2376 |
| real_data | ETTh1.csv | ci_patch_jepa | 0.6964 | 0.2500 | — | — | -1.8012 | — | — | 1.4007 | 1.4330 | 0.5313 | 8.8691 | 8.8082 | 0.7003 |
| real_data | ETTh1.csv | dynastate_v1_1 | 0.6890 | 0.2500 | — | — | -1.7203 | — | — | 1.2573 | 1.5982 | 0.5313 | 7.5966 | 7.9706 | 0.7003 |
| real_data | ETTh2.csv | ci_patch_jepa | 0.7052 | 0.2500 | — | — | 0.0718 | — | — | 0.3907 | 0.4258 | 0.1743 | 3.5364 | 3.5580 | 0.2163 |
| real_data | ETTh2.csv | dynastate_v1_1 | 0.6993 | 0.3125 | — | — | 0.0869 | — | — | 0.4285 | 0.4349 | 0.1743 | 3.0691 | 3.2247 | 0.2163 |
| real_data | exchange_rate.csv | ci_patch_jepa | 0.6990 | 0.2500 | — | — | -11.4935 | — | — | 0.0948 | 0.1043 | 0.0483 | 0.6809 | 0.6985 | 0.1264 |
| real_data | exchange_rate.csv | dynastate_v1_1 | 0.6957 | 0.2500 | — | — | -11.6166 | — | — | 0.1002 | 0.1195 | 0.0483 | 0.6118 | 0.6155 | 0.1264 |

## Synthetic State Recovery

| Experiment | Variant | Slow R² | Oscillator R² | Fast R² | Regime accuracy | Slow rank | Fast rank |
|---|---|---:|---:|---:|---:|---:|---:|
| exp1_falsification | mode1_naive | -19.1813 | -0.0380 | -0.0514 | 0.3000 | 1.6293 | 19.0896 |
| exp1_falsification | mode2_naive | -21.8111 | -0.0536 | -0.0354 | 0.3000 | 1.6082 | 16.7087 |
| exp1_falsification | vanilla_jepa | -18.2526 | -0.2580 | -0.3777 | 0.3000 | 1.8896 | 9.9355 |
| exp1_falsification | dynastate_v1_1 | -36.4221 | -0.0616 | -0.2062 | 0.4500 | 2.0658 | 11.9670 |
| exp2_constraints | ci | -23.9417 | -0.4164 | -0.3598 | 0.4500 | 1.9097 | 10.0641 |
| exp2_constraints | frequency_route | -22.7990 | -0.0053 | -1.3322 | 0.4500 | 2.0026 | 10.9101 |
| exp2_constraints | causal_sharp_lag | -27.3453 | -0.8184 | -8.8473 | 0.4500 | 2.0090 | 12.2931 |
| exp2_constraints | delta_and_loo | -47.0029 | -0.3415 | -2.4359 | 0.4500 | 2.0465 | 12.5232 |
| exp3_collapse | none | -44.3488 | -0.0352 | -0.1289 | 0.4500 | 2.0661 | 11.8518 |
| exp3_collapse | sig_0.001 | -37.4560 | -0.0561 | -0.1671 | 0.4500 | 2.0675 | 11.9646 |
| exp3_collapse | sig_0.003 | -36.4221 | -0.0616 | -0.2062 | 0.4500 | 2.0658 | 11.9670 |
| exp3_collapse | sig_0.01 | -41.0499 | -0.0226 | -0.1862 | 0.4500 | 2.0620 | 11.9151 |
| exp3_collapse | sig_0.05 | -43.9690 | -0.0019 | -0.1905 | 0.4500 | 2.0642 | 11.3604 |
| exp3_collapse | all_subspaces | -49.1132 | -0.0123 | -0.2504 | 0.3000 | 2.0986 | 11.7401 |
| exp3_collapse | no_recon | -53.4367 | -0.1396 | -0.0516 | 0.4500 | 2.0924 | 11.9231 |
| exp3_collapse | sequential_batch | -52.1971 | -0.1731 | -0.0030 | 0.4500 | 2.0559 | 11.9217 |
