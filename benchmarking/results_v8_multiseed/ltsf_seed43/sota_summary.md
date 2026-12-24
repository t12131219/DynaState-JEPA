# DynaState-JEPA v2.1 vs. SOTA Time-Series SSL Benchmark (Protocol v8, Top-Venue LTSF Aligned, $L=336$)

## Track A: Unseen-Channel State Decoding (`OOD_var` $R^2$ ↑)

| Dataset | DynaState-JEPA v2.1 (Ours) | DynaState v2.1 (Random Init) | TS-JEPA | TS-JEPA (Random Init) | ShuffleMTM |
|---|---:|---:|---:|---:|---:|
| ETTh1 | 0.0969 | 0.0753 | 0.0383 | 0.1049 | 0.0885 |
| weather | 0.5099 | 0.4985 | 0.5088 | 0.4763 | 0.5012 |
| synthetic | 0.1328 | 0.1933 | 0.2167 | 0.2058 | 0.2523 |

### Synthetic White-Box State Recovery ($R^2$ ↑) & Regime Accuracy (↑)

| Model | `s_slow` $R^2$ | `s_osc` $R^2$ | `s_fast` $R^2$ | Regime Acc | `OOD_var` $R^2$ | Eff. Rank |
|---|---:|---:|---:|---:|---:|---:|
| DynaState-JEPA v2.1 (Ours) | -0.0098 | 0.3775 | 0.0511 | 0.4015 | 0.1328 | 48.10 |
| DynaState v2.1 (Random Init) | 0.2431 | 0.4104 | 0.0019 | 0.4170 | 0.1933 | 31.69 |
| TS-JEPA | 0.1245 | 0.4092 | 0.1193 | 0.4942 | 0.2167 | 7.57 |
| TS-JEPA (Random Init) | -0.0071 | 0.3980 | 0.0931 | 0.4826 | 0.2058 | 13.11 |
| ShuffleMTM | 0.1211 | 0.4870 | 0.1529 | 0.4595 | 0.2523 | 16.21 |

## Track B-1: Frozen Linear Probing (Flatten-Patch Head / TS2Vec Ridge, stride=1 Full Test, MSE ↓ / MAE ↓)

| Dataset | H | DynaState-JEPA v2.1 (Ours) | DynaState v2.1 (Random Init) | TS-JEPA | TS-JEPA (Random Init) | ShuffleMTM | DLinear (AAAI'23, Sup.) | RevIN-DLinear (Sup. Ref.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ETTh1 | 96 | 0.3577 / 0.3879 | 0.3661 / 0.3929 | 0.3559 / 0.3873 | 0.3585 / 0.3867 | 0.3807 / 0.4024 | 0.3840 / 0.4153 | 0.3852 / 0.4108 |
| ETTh1 | 192 | 0.3858 / 0.4044 | 0.4048 / 0.4145 | 0.3841 / 0.4028 | 0.3835 / 0.4002 | 0.4147 / 0.4224 | 0.4177 / 0.4355 | 0.3843 / 0.4053 |
| ETTh1 | 336 | 0.4025 / 0.4198 | 0.4111 / 0.4234 | 0.4027 / 0.4179 | 0.4010 / 0.4148 | 0.4336 / 0.4376 | 0.4366 / 0.4536 | 0.3973 / 0.4143 |
| ETTh1 | 720 | 0.4884 / 0.4850 | 0.4660 / 0.4683 | 0.4674 / 0.4748 | 0.4813 / 0.4755 | 0.5261 / 0.4980 | 0.5015 / 0.5087 | 0.4460 / 0.4596 |
| weather | 96 | 0.1616 / 0.2145 | 0.1628 / 0.2155 | 0.1568 / 0.2086 | 0.1687 / 0.2208 | 0.1570 / 0.2085 | 0.1725 / 0.2378 | 0.1716 / 0.2246 |
| weather | 192 | 0.2032 / 0.2519 | 0.2042 / 0.2527 | 0.1987 / 0.2477 | 0.2098 / 0.2571 | 0.1992 / 0.2480 | 0.2103 / 0.2738 | 0.2112 / 0.2593 |
| weather | 336 | 0.2529 / 0.2885 | 0.2535 / 0.2884 | 0.2484 / 0.2847 | 0.2584 / 0.2924 | 0.2497 / 0.2863 | 0.2573 / 0.3130 | 0.2604 / 0.2946 |
| weather | 720 | 0.3271 / 0.3373 | 0.3275 / 0.3378 | 0.3232 / 0.3342 | 0.3312 / 0.3403 | 0.3253 / 0.3368 | 0.3383 / 0.3793 | 0.3433 / 0.3509 |
| synthetic | 96 | 2.7062 / 1.2793 | 2.6863 / 1.2748 | 2.6521 / 1.2673 | 2.6934 / 1.2766 | 2.7045 / 1.2792 | 2.6080 / 1.2622 | 2.6431 / 1.2662 |
| synthetic | 192 | 2.8582 / 1.3100 | 2.8015 / 1.2989 | 2.8126 / 1.3017 | 2.8253 / 1.3040 | 2.8634 / 1.3118 | 2.5126 / 1.2397 | 2.9548 / 1.3365 |
| synthetic | 336 | 2.9711 / 1.3356 | 2.9416 / 1.3289 | 2.9384 / 1.3302 | 2.9421 / 1.3308 | 2.9671 / 1.3346 | 2.6026 / 1.2663 | 2.9517 / 1.3343 |
| synthetic | 720 | 3.0182 / 1.3515 | 3.0125 / 1.3498 | 3.0565 / 1.3660 | 3.0191 / 1.3530 | 3.0393 / 1.3556 | 2.6975 / 1.2889 | 3.0570 / 1.3642 |

## Track B-2: End-to-End Fine-Tuning (ShuffleMTM Protocol, stride=1 Full Test, MSE ↓ / MAE ↓)

| Dataset | H | DynaState-JEPA v2.1 (Ours) | DynaState v2.1 (Random Init) | TS-JEPA | TS-JEPA (Random Init) | ShuffleMTM | DLinear (AAAI'23, Sup.) | RevIN-DLinear (Sup. Ref.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ETTh1 | 96 | 0.3587 / 0.3898 | 0.3632 / 0.3918 | 0.3550 / 0.3890 | 0.3573 / 0.3889 | 0.3665 / 0.3965 | 0.3840 / 0.4153 | 0.3852 / 0.4108 |
| ETTh1 | 192 | 0.3877 / 0.4068 | 0.4111 / 0.4222 | 0.3813 / 0.4035 | 0.3829 / 0.4026 | 0.4134 / 0.4289 | 0.4177 / 0.4355 | 0.3843 / 0.4053 |
| ETTh1 | 336 | 0.4139 / 0.4307 | 0.4115 / 0.4238 | 0.4237 / 0.4345 | 0.4090 / 0.4239 | 0.4194 / 0.4311 | 0.4366 / 0.4536 | 0.3973 / 0.4143 |
| ETTh1 | 720 | 0.4967 / 0.4910 | 0.4641 / 0.4675 | 0.4697 / 0.4753 | 0.4729 / 0.4723 | 0.4838 / 0.4783 | 0.5015 / 0.5087 | 0.4460 / 0.4596 |
| weather | 96 | 0.1521 / 0.2035 | 0.1520 / 0.2037 | 0.1501 / 0.1996 | 0.1503 / 0.2005 | 0.1489 / 0.1991 | 0.1725 / 0.2378 | 0.1716 / 0.2246 |
| weather | 192 | 0.1931 / 0.2448 | 0.1934 / 0.2455 | 0.1914 / 0.2426 | 0.1914 / 0.2401 | 0.1901 / 0.2408 | 0.2103 / 0.2738 | 0.2112 / 0.2593 |
| weather | 336 | 0.2464 / 0.2848 | 0.2483 / 0.2858 | 0.2467 / 0.2846 | 0.2445 / 0.2844 | 0.2500 / 0.2858 | 0.2573 / 0.3130 | 0.2604 / 0.2946 |
| weather | 720 | 0.3236 / 0.3377 | 0.3270 / 0.3406 | 0.3253 / 0.3367 | 0.3259 / 0.3347 | 0.3249 / 0.3350 | 0.3383 / 0.3793 | 0.3433 / 0.3509 |
| synthetic | 96 | 2.6460 / 1.2659 | 2.7480 / 1.2885 | 2.6748 / 1.2724 | 2.6506 / 1.2677 | 2.7180 / 1.2811 | 2.6080 / 1.2622 | 2.6431 / 1.2662 |
| synthetic | 192 | 2.8384 / 1.3045 | 2.8567 / 1.3109 | 2.8285 / 1.3061 | 2.8061 / 1.3006 | 2.8657 / 1.3144 | 2.5126 / 1.2397 | 2.9548 / 1.3365 |
| synthetic | 336 | 2.9603 / 1.3333 | 2.8912 / 1.3189 | 2.9216 / 1.3262 | 2.9267 / 1.3273 | 2.9834 / 1.3379 | 2.6026 / 1.2663 | 2.9517 / 1.3343 |
| synthetic | 720 | 2.9483 / 1.3386 | 2.9612 / 1.3396 | 2.9876 / 1.3457 | 3.0102 / 1.3495 | 3.0451 / 1.3577 | 2.6975 / 1.2889 | 3.0570 / 1.3642 |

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
| ETTh1 | linear_probe | 0.4060 | 0.4025 | +0.87% | 0.4120 | 0.4086 | +0.83% |
| ETTh1 | finetune | 0.4055 | 0.4074 | -0.47% | 0.4125 | 0.4142 | -0.43% |
| weather | linear_probe | 0.2420 | 0.2318 | +4.24% | 0.2370 | 0.2362 | +0.33% |
| weather | finetune | 0.2280 | 0.2284 | -0.16% | 0.2302 | 0.2288 | +0.61% |
| synthetic | linear_probe | 2.8700 | 2.8649 | +0.18% | 2.8605 | 2.8884 | -0.98% |
| synthetic | finetune | 2.8484 | 2.8531 | -0.17% | 2.8643 | 2.8483 | +0.56% |

## Efficiency Profile (Params, Peak VRAM MB, ms/step)

| Dataset | Model | Params | Peak VRAM (MB) | ms/step | Final Loss |
|---|---|---:|---:|---:|---:|
| ETTh1 | DynaState-JEPA v2.1 (Ours) | 1,773,344 | 778.8 | 185.18 | 0.3483 |
| ETTh1 | DynaState v2.1 (Random Init) | 1,773,344 | 0.0 | 0.00 | — |
| ETTh1 | TS-JEPA | 2,049,024 | 323.0 | 21.19 | 0.0231 |
| ETTh1 | TS-JEPA (Random Init) | 2,049,024 | 0.0 | 0.00 | — |
| ETTh1 | ShuffleMTM | 1,628,044 | 811.8 | 25.46 | 0.7641 |
| weather | DynaState-JEPA v2.1 (Ours) | 1,773,344 | 2175.2 | 184.18 | 0.2611 |
| weather | DynaState v2.1 (Random Init) | 1,773,344 | 0.0 | 0.00 | — |
| weather | TS-JEPA | 2,049,024 | 893.2 | 22.14 | 0.0361 |
| weather | TS-JEPA (Random Init) | 2,049,024 | 0.0 | 0.00 | — |
| weather | ShuffleMTM | 1,628,044 | 2357.3 | 39.36 | 0.5952 |
| synthetic | DynaState-JEPA v2.1 (Ours) | 1,773,344 | 1281.4 | 187.94 | 0.4283 |
| synthetic | DynaState v2.1 (Random Init) | 1,773,344 | 0.0 | 0.00 | — |
| synthetic | TS-JEPA | 2,049,024 | 527.1 | 22.77 | 0.0122 |
| synthetic | TS-JEPA (Random Init) | 2,049,024 | 0.0 | 0.00 | — |
| synthetic | ShuffleMTM | 1,628,044 | 1367.2 | 27.45 | 0.9568 |
