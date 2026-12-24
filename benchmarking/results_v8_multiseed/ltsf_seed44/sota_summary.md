# DynaState-JEPA v2.1 vs. SOTA Time-Series SSL Benchmark (Protocol v8, Top-Venue LTSF Aligned, $L=336$)

## Track A: Unseen-Channel State Decoding (`OOD_var` $R^2$ ↑)

| Dataset | DynaState-JEPA v2.1 (Ours) | DynaState v2.1 (Random Init) | TS-JEPA | TS-JEPA (Random Init) | ShuffleMTM |
|---|---:|---:|---:|---:|---:|
| ETTh1 | 0.0207 | 0.0635 | 0.1984 | 0.1384 | 0.1743 |
| weather | 0.3639 | 0.4136 | 0.4124 | 0.3814 | 0.4272 |
| synthetic | 0.1747 | 0.1685 | 0.2490 | 0.1681 | 0.1751 |

### Synthetic White-Box State Recovery ($R^2$ ↑) & Regime Accuracy (↑)

| Model | `s_slow` $R^2$ | `s_osc` $R^2$ | `s_fast` $R^2$ | Regime Acc | `OOD_var` $R^2$ | Eff. Rank |
|---|---:|---:|---:|---:|---:|---:|
| DynaState-JEPA v2.1 (Ours) | 0.0971 | 0.3894 | 0.1121 | 0.4363 | 0.1747 | 50.17 |
| DynaState v2.1 (Random Init) | 0.0911 | 0.4046 | 0.0759 | 0.3861 | 0.1685 | 32.80 |
| TS-JEPA | 0.0646 | 0.3999 | 0.1296 | 0.5328 | 0.2490 | 6.12 |
| TS-JEPA (Random Init) | -0.0803 | 0.4256 | 0.1234 | 0.4826 | 0.1681 | 13.27 |
| ShuffleMTM | 0.1725 | 0.4766 | 0.1169 | 0.4788 | 0.1751 | 17.60 |

## Track B-1: Frozen Linear Probing (Flatten-Patch Head / TS2Vec Ridge, stride=1 Full Test, MSE ↓ / MAE ↓)

| Dataset | H | DynaState-JEPA v2.1 (Ours) | DynaState v2.1 (Random Init) | TS-JEPA | TS-JEPA (Random Init) | ShuffleMTM | DLinear (AAAI'23, Sup.) | RevIN-DLinear (Sup. Ref.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ETTh1 | 96 | 0.3642 / 0.3917 | 0.3675 / 0.3942 | 0.3607 / 0.3901 | 0.3621 / 0.3891 | 0.3795 / 0.4001 | 0.3735 / 0.4071 | 0.3543 / 0.3835 |
| ETTh1 | 192 | 0.3966 / 0.4101 | 0.3972 / 0.4102 | 0.3932 / 0.4089 | 0.3933 / 0.4068 | 0.4145 / 0.4192 | 0.4245 / 0.4454 | 0.3929 / 0.4097 |
| ETTh1 | 336 | 0.4174 / 0.4277 | 0.4100 / 0.4229 | 0.4157 / 0.4269 | 0.4170 / 0.4251 | 0.4346 / 0.4360 | 0.4430 / 0.4555 | 0.4174 / 0.4342 |
| ETTh1 | 720 | 0.4788 / 0.4757 | 0.4598 / 0.4632 | 0.4590 / 0.4648 | 0.4845 / 0.4779 | 0.4871 / 0.4767 | 0.5108 / 0.5182 | 0.4475 / 0.4603 |
| weather | 96 | 0.1594 / 0.2119 | 0.1630 / 0.2162 | 0.1573 / 0.2088 | 0.1690 / 0.2212 | 0.1570 / 0.2090 | 0.1857 / 0.2537 | 0.1706 / 0.2240 |
| weather | 192 | 0.2011 / 0.2503 | 0.2049 / 0.2534 | 0.1997 / 0.2482 | 0.2099 / 0.2570 | 0.1986 / 0.2479 | 0.2203 / 0.2856 | 0.2214 / 0.2691 |
| weather | 336 | 0.2511 / 0.2872 | 0.2539 / 0.2891 | 0.2492 / 0.2854 | 0.2582 / 0.2921 | 0.2491 / 0.2857 | 0.2639 / 0.3151 | 0.2600 / 0.2942 |
| weather | 720 | 0.3260 / 0.3371 | 0.3272 / 0.3375 | 0.3239 / 0.3351 | 0.3316 / 0.3407 | 0.3247 / 0.3364 | 0.3379 / 0.3781 | 0.3412 / 0.3503 |
| synthetic | 96 | 2.6781 / 1.2733 | 2.6986 / 1.2772 | 2.6434 / 1.2655 | 2.6511 / 1.2670 | 2.7359 / 1.2851 | 2.6323 / 1.2662 | 2.7838 / 1.3004 |
| synthetic | 192 | 2.8217 / 1.3029 | 2.8340 / 1.3053 | 2.7807 / 1.2950 | 2.7923 / 1.2972 | 2.8968 / 1.3175 | 2.6645 / 1.2770 | 2.8601 / 1.3155 |
| synthetic | 336 | 2.9482 / 1.3307 | 2.9277 / 1.3263 | 2.9083 / 1.3230 | 2.9193 / 1.3255 | 2.9567 / 1.3332 | 2.6602 / 1.2774 | 3.0262 / 1.3534 |
| synthetic | 720 | 3.0614 / 1.3612 | 3.0301 / 1.3538 | 2.9996 / 1.3489 | 3.0087 / 1.3510 | 3.0390 / 1.3561 | 2.5631 / 1.2575 | 3.0515 / 1.3633 |

## Track B-2: End-to-End Fine-Tuning (ShuffleMTM Protocol, stride=1 Full Test, MSE ↓ / MAE ↓)

| Dataset | H | DynaState-JEPA v2.1 (Ours) | DynaState v2.1 (Random Init) | TS-JEPA | TS-JEPA (Random Init) | ShuffleMTM | DLinear (AAAI'23, Sup.) | RevIN-DLinear (Sup. Ref.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ETTh1 | 96 | 0.3600 / 0.3914 | 0.3841 / 0.4083 | 0.3733 / 0.4024 | 0.3751 / 0.4020 | 0.3650 / 0.3952 | 0.3735 / 0.4071 | 0.3543 / 0.3835 |
| ETTh1 | 192 | 0.3858 / 0.4059 | 0.3903 / 0.4083 | 0.3819 / 0.4044 | 0.3789 / 0.4011 | 0.4001 / 0.4153 | 0.4245 / 0.4454 | 0.3929 / 0.4097 |
| ETTh1 | 336 | 0.3945 / 0.4162 | 0.4061 / 0.4218 | 0.4025 / 0.4214 | 0.3966 / 0.4158 | 0.4170 / 0.4292 | 0.4430 / 0.4555 | 0.4174 / 0.4342 |
| ETTh1 | 720 | 0.4692 / 0.4707 | 0.4890 / 0.4833 | 0.4486 / 0.4605 | 0.4629 / 0.4681 | 0.4799 / 0.4732 | 0.5108 / 0.5182 | 0.4475 / 0.4603 |
| weather | 96 | 0.1524 / 0.2029 | 0.1513 / 0.2038 | 0.1494 / 0.2018 | 0.1531 / 0.2048 | 0.1491 / 0.1995 | 0.1857 / 0.2537 | 0.1706 / 0.2240 |
| weather | 192 | 0.1935 / 0.2428 | 0.1936 / 0.2440 | 0.1934 / 0.2443 | 0.1928 / 0.2423 | 0.1955 / 0.2438 | 0.2203 / 0.2856 | 0.2214 / 0.2691 |
| weather | 336 | 0.2440 / 0.2821 | 0.2463 / 0.2837 | 0.2442 / 0.2829 | 0.2463 / 0.2839 | 0.2520 / 0.2895 | 0.2639 / 0.3151 | 0.2600 / 0.2942 |
| weather | 720 | 0.3213 / 0.3337 | 0.3293 / 0.3419 | 0.3260 / 0.3359 | 0.3212 / 0.3339 | 0.3243 / 0.3337 | 0.3379 / 0.3781 | 0.3412 / 0.3503 |
| synthetic | 96 | 2.6977 / 1.2767 | 2.6778 / 1.2720 | 2.6495 / 1.2677 | 2.6543 / 1.2681 | 2.7431 / 1.2912 | 2.6323 / 1.2662 | 2.7838 / 1.3004 |
| synthetic | 192 | 2.8168 / 1.3035 | 2.8682 / 1.3143 | 2.7753 / 1.2949 | 2.7850 / 1.2964 | 2.8832 / 1.3151 | 2.6645 / 1.2770 | 2.8601 / 1.3155 |
| synthetic | 336 | 2.9368 / 1.3290 | 2.8821 / 1.3178 | 2.9181 / 1.3255 | 2.9296 / 1.3276 | 3.0411 / 1.3528 | 2.6602 / 1.2774 | 3.0262 / 1.3534 |
| synthetic | 720 | 2.9383 / 1.3359 | 3.0122 / 1.3507 | 2.9787 / 1.3442 | 2.9881 / 1.3461 | 3.0278 / 1.3545 | 2.5631 / 1.2575 | 3.0515 / 1.3633 |

## Track C: Catastrophic Sensor Blackout — Virtual Sensing (30% & 50% Permanent Drop, MSE ↓ / $R^2$ ↑)

| Dataset | Blackout | DynaState-JEPA v2.1 (Ours) | DynaState v2.1 (Random Init) | TS-JEPA | TS-JEPA (Random Init) | ShuffleMTM |
|---|---|---:|---:|---:|---:|---:|
| ETTh1 | 30pct | — | — | — | — | — |
| ETTh1 | 50pct | — | — | — | — | — |
| weather | 30pct | — | — | — | — | — |
| weather | 50pct | — | — | — | — | — |
| synthetic | 30pct | — | — | — | — | — |
| synthetic | 50pct | — | — | — | — | — |

## Track D-1: Silent Relational / Coupling Anomaly Detection (Unified Fair Score AUROC / PR-AUC ↑, + Graph-Break & Raw-Corr Diagnostics)

| Dataset | Raw-Corr Ref. | DynaState-JEPA v2.1 (Ours) | DynaState v2.1 (Random Init) | TS-JEPA | TS-JEPA (Random Init) | ShuffleMTM |
|---|---:|---:|---:|---:|---:|---:|

## 2x2 Temporal JEPA Backbone Diagnostic (Avg 4H MSE ↓ & Pretraining Gain $\Delta_{\text{JEPA}}$)

| Dataset | Protocol | TS-JEPA (Rand) | TS-JEPA (JEPA) | $\Delta$ TS-JEPA | DynaState v2.1 (Rand) | DynaState v2.1 (JEPA) | $\Delta$ DynaState |
|---|---|---:|---:|---:|---:|---:|---:|
| ETTh1 | linear_probe | 0.4142 | 0.4071 | +1.71% | 0.4087 | 0.4142 | -1.37% |
| ETTh1 | finetune | 0.4034 | 0.4016 | +0.45% | 0.4174 | 0.4024 | +3.60% |
| weather | linear_probe | 0.2422 | 0.2325 | +3.97% | 0.2373 | 0.2344 | +1.20% |
| weather | finetune | 0.2283 | 0.2282 | +0.05% | 0.2301 | 0.2278 | +1.02% |
| synthetic | linear_probe | 2.8428 | 2.8330 | +0.35% | 2.8726 | 2.8774 | -0.17% |
| synthetic | finetune | 2.8392 | 2.8304 | +0.31% | 2.8601 | 2.8474 | +0.44% |

## Efficiency Profile (Params, Peak VRAM MB, ms/step)

| Dataset | Model | Params | Peak VRAM (MB) | ms/step | Final Loss |
|---|---|---:|---:|---:|---:|
| ETTh1 | DynaState-JEPA v2.1 (Ours) | 1,773,344 | 777.8 | 183.39 | 0.3625 |
| ETTh1 | DynaState v2.1 (Random Init) | 1,773,344 | 0.0 | 0.00 | — |
| ETTh1 | TS-JEPA | 2,049,024 | 323.0 | 21.04 | 0.0219 |
| ETTh1 | TS-JEPA (Random Init) | 2,049,024 | 0.0 | 0.00 | — |
| ETTh1 | ShuffleMTM | 1,628,044 | 811.8 | 26.03 | 0.7772 |
| weather | DynaState-JEPA v2.1 (Ours) | 1,773,344 | 2176.1 | 186.62 | 0.3030 |
| weather | DynaState v2.1 (Random Init) | 1,773,344 | 0.0 | 0.00 | — |
| weather | TS-JEPA | 2,049,024 | 893.2 | 21.96 | 0.0403 |
| weather | TS-JEPA (Random Init) | 2,049,024 | 0.0 | 0.00 | — |
| weather | ShuffleMTM | 1,628,044 | 2357.3 | 39.07 | 0.6116 |
| synthetic | DynaState-JEPA v2.1 (Ours) | 1,773,344 | 1281.7 | 185.36 | 0.4434 |
| synthetic | DynaState v2.1 (Random Init) | 1,773,344 | 0.0 | 0.00 | — |
| synthetic | TS-JEPA | 2,049,024 | 527.1 | 23.20 | 0.0094 |
| synthetic | TS-JEPA (Random Init) | 2,049,024 | 0.0 | 0.00 | — |
| synthetic | ShuffleMTM | 1,628,044 | 1367.2 | 27.51 | 0.9559 |
