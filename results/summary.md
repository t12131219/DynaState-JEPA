# DynaState-JEPA MVP

Run mode **quick** on **cpu**.

| Experiment | Dataset | Variant | Val pred loss | Transition R@1 | Lag MAE | Graph AUC | OOD R² | Last MSE | Mean MSE | DLinear MSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| exp1_falsification | synthetic | mode1_naive | 0.0088 | — | — | — | -0.0540 | — | — | — |
| exp1_falsification | synthetic | mode2_naive | 0.0147 | — | — | — | -0.0524 | — | — | — |
| exp1_falsification | synthetic | vanilla_jepa | 0.7165 | 0.1875 | — | — | -0.0543 | — | — | — |
| exp1_falsification | synthetic | dynastate_mvp | 0.6726 | 0.2500 | 16.7653 | 0.4757 | -0.0555 | — | — | — |
| exp2_constraints | synthetic | ci | 0.6872 | 0.2500 | — | — | -0.0551 | — | — | — |
| exp2_constraints | synthetic | frequency_route | 0.6827 | 0.2500 | 4.5800 | 0.5045 | -0.0509 | — | — | — |
| exp2_constraints | synthetic | sharp_lag | 0.7589 | 0.2500 | 4.2625 | 0.4855 | -0.0510 | — | — | — |
| exp2_constraints | synthetic | delta_and_loo | 0.7473 | 0.2500 | 6.8273 | 0.4822 | -0.0509 | — | — | — |
| exp2_constraints | weather.csv | ci | 0.6691 | 0.2500 | — | — | -72982072393728.0000 | 0.2193 | 0.2430 | 0.1940 |
| exp2_constraints | weather.csv | frequency_route | 0.6844 | 0.2500 | — | — | -73235299303424.0000 | 0.2232 | 0.2614 | 0.1940 |
| exp2_constraints | weather.csv | sharp_lag | 0.7609 | 0.2500 | — | — | -72740463706112.0000 | 0.2353 | 0.2666 | 0.1940 |
| exp2_constraints | weather.csv | delta_and_loo | 0.7563 | 0.2500 | — | — | -73434025426944.0000 | 0.2306 | 0.2512 | 0.1940 |
| exp2_constraints | ETTh2.csv | ci | 0.6734 | 0.2500 | — | — | -1.1881 | 0.2369 | 0.2452 | 0.1742 |
| exp2_constraints | ETTh2.csv | frequency_route | 0.6683 | 0.2500 | — | — | -1.2345 | 0.2536 | 0.2663 | 0.1742 |
| exp2_constraints | ETTh2.csv | sharp_lag | 0.7554 | 0.2500 | — | — | -1.1380 | 0.2478 | 0.2846 | 0.1742 |
| exp2_constraints | ETTh2.csv | delta_and_loo | 0.7631 | 0.2500 | — | — | -1.1189 | 0.2472 | 0.2892 | 0.1742 |
| exp3_collapse | synthetic | none | 0.6774 | 0.2500 | 17.5267 | 0.4759 | -0.0533 | — | — | — |
| exp3_collapse | synthetic | all | 0.6787 | 0.2500 | 14.7110 | 0.4774 | -0.0470 | — | — | — |
| exp3_collapse | synthetic | fast_only | 0.6726 | 0.2500 | 16.7653 | 0.4757 | -0.0555 | — | — | — |
| exp3_collapse | synthetic | no_recon | 0.6829 | 0.2500 | 10.0930 | 0.4784 | -0.0536 | — | — | — |
| exp3_collapse | synthetic | sequential_batch | 0.6791 | 0.2500 | 16.5800 | 0.4842 | -0.0556 | — | — | — |
| real_data | weather.csv | ci_patch_jepa | 0.6691 | 0.2500 | — | — | -72982072393728.0000 | 0.2193 | 0.2430 | 0.1940 |
| real_data | weather.csv | dynastate_mvp | 0.6789 | 0.2500 | — | — | -75755044208640.0000 | 0.2140 | 0.2767 | 0.1940 |
| real_data | ETTh2.csv | ci_patch_jepa | 0.6734 | 0.2500 | — | — | -1.1881 | 0.2369 | 0.2452 | 0.1742 |
| real_data | ETTh2.csv | dynastate_mvp | 0.6859 | 0.2500 | — | — | -1.2625 | 0.2422 | 0.2730 | 0.1742 |
| real_data | exchange_rate.csv | ci_patch_jepa | 0.6573 | 0.2500 | — | — | -27.5245 | 0.0606 | 0.0971 | 0.0508 |
| real_data | exchange_rate.csv | dynastate_mvp | 0.6642 | 0.2500 | — | — | -27.1548 | 0.0639 | 0.0988 | 0.0508 |

## Synthetic State Recovery

| Experiment | Variant | Slow R² | Oscillator R² | Fast R² | Regime accuracy | Slow rank | Fast rank |
|---|---|---:|---:|---:|---:|---:|---:|
| exp1_falsification | mode1_naive | -46.2268 | -0.0003 | -2.5431 | 0.4500 | 21.1116 | 23.2903 |
| exp1_falsification | mode2_naive | -53.8056 | -0.0430 | -2.6868 | 0.4500 | 19.1303 | 20.8608 |
| exp1_falsification | vanilla_jepa | -26.4124 | -0.9501 | -0.9413 | 0.4500 | 12.1158 | 10.4836 |
| exp1_falsification | dynastate_mvp | -38.2511 | -1.1882 | -0.2247 | 0.4500 | 13.4814 | 13.4814 |
| exp2_constraints | ci | -38.7303 | -0.0952 | -3.7789 | 0.4500 | 13.0773 | 11.6426 |
| exp2_constraints | frequency_route | -65.5267 | -0.0326 | -2.4004 | 0.4500 | 12.5515 | 12.9175 |
| exp2_constraints | sharp_lag | -68.8002 | -5.0498 | -0.5074 | 0.4500 | 11.8089 | 12.2473 |
| exp2_constraints | delta_and_loo | -59.5785 | -5.9016 | -0.9478 | 0.4500 | 11.4490 | 11.7118 |
| exp3_collapse | none | -70.8219 | -1.2377 | -0.2803 | 0.4500 | 13.1781 | 13.2012 |
| exp3_collapse | all | -68.5137 | -1.3065 | -0.1602 | 0.4500 | 13.5860 | 13.9102 |
| exp3_collapse | fast_only | -38.2511 | -1.1882 | -0.2247 | 0.4500 | 13.4814 | 13.4814 |
| exp3_collapse | no_recon | -50.5934 | -0.0710 | -0.0091 | 0.4500 | 14.5290 | 14.6489 |
| exp3_collapse | sequential_batch | -58.5459 | -2.8678 | -0.3498 | 0.4500 | 14.1797 | 14.7776 |
