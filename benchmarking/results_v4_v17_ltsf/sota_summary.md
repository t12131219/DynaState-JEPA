# DynaState-JEPA v1.3 vs. SOTA Time-Series SSL Benchmark (Top-Venue LTSF Aligned, $L=336$)

## Track A: Unseen-Channel State Decoding (`OOD_var` $R^2$ ↑)

| Dataset | DynaState-JEPA v1.7 (Ours) | ShuffleMTM |
|---|---:|---:|
| weather | 0.3093 | 0.3625 |
| ETTh1 | 0.0554 | 0.2200 |
| ETTh2 | 0.1868 | 0.1744 |
| electricity | 0.3165 | 0.5481 |
| traffic | 0.1416 | 0.0709 |
| synthetic | 0.0233 | 0.0696 |

### Synthetic White-Box State Recovery ($R^2$ ↑) & Regime Accuracy (↑)

| Model | `s_slow` $R^2$ | `s_osc` $R^2$ | `s_fast` $R^2$ | Regime Acc | `OOD_var` $R^2$ | Eff. Rank |
|---|---:|---:|---:|---:|---:|---:|
| DynaState-JEPA v1.7 (Ours) | -0.1894 | 0.2666 | -0.0380 | 0.4749 | 0.0233 | 47.98 |
| ShuffleMTM | 0.1088 | 0.4894 | 0.1766 | 0.5174 | 0.0696 | 15.30 |

## Track B-1: Frozen Linear Probing (Flatten-Patch Head / TS2Vec Ridge, stride=1 Full Test, MSE ↓ / MAE ↓)

| Dataset | H | DynaState-JEPA v1.7 (Ours) | ShuffleMTM | DLinear (Sup.) |
|---|---:|---:|---:|---:|
| weather | 96 | 0.1593 / 0.2110 | 0.1605 / 0.2128 | 0.1704 / 0.2237 |
| weather | 192 | 0.2017 / 0.2503 | 0.2025 / 0.2511 | 0.2111 / 0.2589 |
| weather | 336 | 0.2516 / 0.2875 | 0.2517 / 0.2879 | 0.2600 / 0.2942 |
| weather | 720 | 0.3270 / 0.3377 | 0.3260 / 0.3379 | 0.3331 / 0.3417 |
| ETTh1 | 96 | 0.3694 / 0.3965 | 0.3851 / 0.4058 | 0.3502 / 0.3798 |
| ETTh1 | 192 | 0.4055 / 0.4170 | 0.4037 / 0.4158 | 0.3750 / 0.3955 |
| ETTh1 | 336 | 0.4274 / 0.4341 | 0.4289 / 0.4370 | 0.3951 / 0.4141 |
| ETTh1 | 720 | 0.5183 / 0.4992 | 0.4971 / 0.4851 | 0.4434 / 0.4581 |
| ETTh2 | 96 | 0.2758 / 0.3413 | 0.2566 / 0.3273 | 0.2391 / 0.3124 |
| ETTh2 | 192 | 0.3243 / 0.3748 | 0.3053 / 0.3630 | 0.2849 / 0.3454 |
| ETTh2 | 336 | 0.3606 / 0.4098 | 0.3337 / 0.3898 | 0.3202 / 0.3786 |
| ETTh2 | 720 | 0.4466 / 0.4672 | 0.4470 / 0.4690 | 0.3928 / 0.4295 |
| electricity | 96 | 0.1358 / 0.2426 | 0.1335 / 0.2368 | 0.1289 / 0.2301 |
| electricity | 192 | 0.1517 / 0.2562 | 0.1500 / 0.2525 | 0.1453 / 0.2440 |
| electricity | 336 | 0.1728 / 0.2746 | 0.1698 / 0.2691 | 0.1656 / 0.2619 |
| electricity | 720 | 0.2196 / 0.3095 | 0.2168 / 0.3043 | 0.2097 / 0.2961 |
| traffic | 96 | 0.4372 / 0.3343 | 0.4100 / 0.3004 | 0.3974 / 0.2718 |
| traffic | 192 | 0.4451 / 0.3352 | 0.4188 / 0.3042 | 0.4070 / 0.2755 |
| traffic | 336 | 0.4610 / 0.3451 | 0.4330 / 0.3127 | 0.4218 / 0.2849 |
| traffic | 720 | 0.4995 / 0.3619 | 0.4724 / 0.3306 | 0.4641 / 0.3071 |
| synthetic | 96 | 2.7052 / 1.2795 | 2.8586 / 1.3185 | 2.6378 / 1.2653 |
| synthetic | 192 | 2.8595 / 1.3119 | 2.8449 / 1.3091 | 2.7835 / 1.2969 |
| synthetic | 336 | 2.9897 / 1.3403 | 3.0479 / 1.3549 | 2.8933 / 1.3213 |
| synthetic | 720 | 3.0645 / 1.3627 | 3.1305 / 1.3806 | 2.9761 / 1.3447 |

## Track B-2: End-to-End Fine-Tuning (ShuffleMTM Protocol, stride=1 Full Test, MSE ↓ / MAE ↓)

| Dataset | H | DynaState-JEPA v1.7 (Ours) | ShuffleMTM | DLinear (Sup.) |
|---|---:|---:|---:|---:|
| weather | 96 | 0.1520 / 0.2017 | 0.1497 / 0.2005 | 0.1704 / 0.2237 |
| weather | 192 | 0.1939 / 0.2435 | 0.1914 / 0.2406 | 0.2111 / 0.2589 |
| weather | 336 | 0.2455 / 0.2832 | 0.2437 / 0.2821 | 0.2600 / 0.2942 |
| weather | 720 | 0.3228 / 0.3346 | 0.3219 / 0.3351 | 0.3331 / 0.3417 |
| ETTh1 | 96 | 0.3976 / 0.4174 | 0.3850 / 0.4069 | 0.3502 / 0.3798 |
| ETTh1 | 192 | 0.4188 / 0.4271 | 0.4131 / 0.4239 | 0.3750 / 0.3955 |
| ETTh1 | 336 | 0.4485 / 0.4487 | 0.4320 / 0.4384 | 0.3951 / 0.4141 |
| ETTh1 | 720 | 0.5163 / 0.4991 | 0.4869 / 0.4823 | 0.4434 / 0.4581 |
| ETTh2 | 96 | 0.2661 / 0.3362 | 0.2538 / 0.3237 | 0.2391 / 0.3124 |
| ETTh2 | 192 | 0.3157 / 0.3691 | 0.3066 / 0.3602 | 0.2849 / 0.3454 |
| ETTh2 | 336 | 0.3346 / 0.3898 | 0.3280 / 0.3883 | 0.3202 / 0.3786 |
| ETTh2 | 720 | 0.4186 / 0.4478 | 0.4281 / 0.4564 | 0.3928 / 0.4295 |
| electricity | 96 | 0.1344 / 0.2400 | 0.1332 / 0.2374 | 0.1289 / 0.2301 |
| electricity | 192 | 0.1514 / 0.2548 | 0.1489 / 0.2500 | 0.1453 / 0.2440 |
| electricity | 336 | 0.1716 / 0.2727 | 0.1695 / 0.2682 | 0.1656 / 0.2619 |
| electricity | 720 | 0.2171 / 0.3076 | 0.2147 / 0.3026 | 0.2097 / 0.2961 |
| traffic | 96 | 0.4317 / 0.3246 | 0.4077 / 0.2995 | 0.3974 / 0.2718 |
| traffic | 192 | 0.4438 / 0.3304 | 0.4186 / 0.3034 | 0.4070 / 0.2755 |
| traffic | 336 | 0.4591 / 0.3393 | 0.4324 / 0.3113 | 0.4218 / 0.2849 |
| traffic | 720 | 0.4998 / 0.3593 | 0.4740 / 0.3332 | 0.4641 / 0.3071 |
| synthetic | 96 | 2.6897 / 1.2763 | 2.7390 / 1.2869 | 2.6378 / 1.2653 |
| synthetic | 192 | 2.8499 / 1.3107 | 2.8591 / 1.3105 | 2.7835 / 1.2969 |
| synthetic | 336 | 2.9558 / 1.3326 | 2.9641 / 1.3355 | 2.8933 / 1.3213 |
| synthetic | 720 | 2.9460 / 1.3389 | 3.0493 / 1.3595 | 2.9761 / 1.3447 |

## Track C: Catastrophic Sensor Blackout — Virtual Sensing (30% & 50% Permanent Drop, MSE ↓ / $R^2$ ↑)

| Dataset | Blackout | DynaState-JEPA v1.7 (Ours) | ShuffleMTM |
|---|---|---:|---:|
| weather | 30pct | 0.6940 / 0.4456 | 0.6219 / 0.5032 |
| weather | 50pct | 0.8062 / 0.2665 | 0.6616 / 0.3980 |
| ETTh1 | 30pct | — | — |
| ETTh1 | 50pct | — | — |
| ETTh2 | 30pct | — | — |
| ETTh2 | 50pct | — | — |
| electricity | 30pct | 0.2717 / 0.2917 | 0.1797 / 0.5308 |
| electricity | 50pct | 0.3252 / 0.1766 | 0.2009 / 0.4915 |
| traffic | 30pct | 0.2541 / 0.1880 | 0.2992 / 0.0437 |
| traffic | 50pct | 0.2565 / 0.1806 | 0.2751 / 0.1213 |
| synthetic | 30pct | 0.4880 / 0.0512 | 0.4098 / 0.2032 |
| synthetic | 50pct | 0.4360 / 0.0579 | 0.4078 / 0.1188 |

## Track D-1: Silent Relational / Coupling Anomaly Detection (Strict AUROC ↑ / PR-AUC ↑)

| Dataset | DynaState-JEPA v1.7 (Ours) | ShuffleMTM |
|---|---:|---:|
| weather | 0.9624 / 0.9602 | 0.3637 / 0.4087 |
| synthetic | 0.7756 / 0.7173 | 0.5731 / 0.5984 |

### Track D-2: Counterfactual Intervention `do(x_0 += +3.0)` on White-Box Causal Graph

| Model | Descendant Response | Non-Descendant Response | Causal Discrimination Ratio ↑ |
|---|---:|---:|---:|
| DynaState-JEPA v1.7 (Ours) | 0.0014 | 0.0015 | 0.931 |
| ShuffleMTM | 0.0000 | 0.0000 | 0.000 |

## Efficiency Profile (Params, Peak VRAM MB, ms/step)

| Dataset | Model | Params | Peak VRAM (MB) | ms/step | Final Loss |
|---|---|---:|---:|---:|---:|
| weather | DynaState-JEPA v1.7 (Ours) | 1,766,696 | 1735.6 | 178.21 | 0.3694 |
| weather | ShuffleMTM | 537,100 | 1356.9 | 24.58 | 0.6440 |
| ETTh1 | DynaState-JEPA v1.7 (Ours) | 1,766,696 | 615.6 | 177.24 | 0.5171 |
| ETTh1 | ShuffleMTM | 537,100 | 468.0 | 21.33 | 0.7362 |
| ETTh2 | DynaState-JEPA v1.7 (Ours) | 1,766,696 | 615.6 | 174.94 | 0.5113 |
| ETTh2 | ShuffleMTM | 537,100 | 468.0 | 20.88 | 0.7070 |
| electricity | DynaState-JEPA v1.7 (Ours) | 1,766,696 | 2630.5 | 188.64 | 0.3706 |
| electricity | ShuffleMTM | 537,100 | 1064.5 | 27.43 | 0.5390 |
| traffic | DynaState-JEPA v1.7 (Ours) | 1,766,696 | 691.8 | 189.13 | 0.3130 |
| traffic | ShuffleMTM | 537,100 | 294.8 | 26.66 | 0.5789 |
| synthetic | DynaState-JEPA v1.7 (Ours) | 1,766,696 | 1012.9 | 183.69 | 0.6145 |
| synthetic | ShuffleMTM | 537,100 | 785.5 | 25.36 | 0.9503 |
