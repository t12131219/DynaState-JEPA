# DynaState-JEPA v1.3 vs. SOTA Time-Series SSL Benchmark (Top-Venue LTSF Aligned, $L=336$)

## Track A: Unseen-Channel State Decoding (`OOD_var` $R^2$ ↑)

| Dataset | DynaState-JEPA v2.0 (Ours) | ShuffleMTM |
|---|---:|---:|
| ETTh1 | 0.1860 | 0.2200 |
| ETTh2 | 0.2175 | 0.1744 |
| weather | 0.4653 | 0.3625 |

## Track B-1: Frozen Linear Probing (Flatten-Patch Head / TS2Vec Ridge, stride=1 Full Test, MSE ↓ / MAE ↓)

| Dataset | H | DynaState-JEPA v2.0 (Ours) | ShuffleMTM | DLinear (Sup.) |
|---|---:|---:|---:|---:|
| ETTh1 | 96 | 0.3766 / 0.4040 | 0.3851 / 0.4058 | 0.3502 / 0.3798 |
| ETTh1 | 192 | 0.4186 / 0.4279 | 0.4037 / 0.4158 | 0.3750 / 0.3955 |
| ETTh1 | 336 | 0.4472 / 0.4466 | 0.4289 / 0.4370 | 0.3951 / 0.4141 |
| ETTh1 | 720 | 0.5090 / 0.4909 | 0.4971 / 0.4851 | 0.4434 / 0.4581 |
| ETTh2 | 96 | 0.2565 / 0.3242 | 0.2566 / 0.3273 | 0.2391 / 0.3124 |
| ETTh2 | 192 | 0.3056 / 0.3615 | 0.3053 / 0.3630 | 0.2849 / 0.3454 |
| ETTh2 | 336 | 0.3415 / 0.3962 | 0.3337 / 0.3898 | 0.3202 / 0.3786 |
| ETTh2 | 720 | 0.4379 / 0.4590 | 0.4470 / 0.4690 | 0.3928 / 0.4295 |
| weather | 96 | 0.1540 / 0.2042 | 0.1605 / 0.2128 | 0.1704 / 0.2237 |
| weather | 192 | 0.1960 / 0.2445 | 0.2025 / 0.2511 | 0.2111 / 0.2589 |
| weather | 336 | 0.2464 / 0.2830 | 0.2517 / 0.2879 | 0.2600 / 0.2942 |
| weather | 720 | 0.3225 / 0.3344 | 0.3260 / 0.3379 | 0.3331 / 0.3417 |

## Track B-2: End-to-End Fine-Tuning (ShuffleMTM Protocol, stride=1 Full Test, MSE ↓ / MAE ↓)

| Dataset | H | DynaState-JEPA v2.0 (Ours) | ShuffleMTM | DLinear (Sup.) |
|---|---:|---:|---:|---:|
| ETTh1 | 96 | 0.3871 / 0.4093 | 0.3850 / 0.4069 | 0.3502 / 0.3798 |
| ETTh1 | 192 | 0.4350 / 0.4357 | 0.4131 / 0.4239 | 0.3750 / 0.3955 |
| ETTh1 | 336 | 0.4654 / 0.4546 | 0.4320 / 0.4384 | 0.3951 / 0.4141 |
| ETTh1 | 720 | 0.5056 / 0.4905 | 0.4869 / 0.4823 | 0.4434 / 0.4581 |
| ETTh2 | 96 | 0.2577 / 0.3235 | 0.2538 / 0.3237 | 0.2391 / 0.3124 |
| ETTh2 | 192 | 0.3014 / 0.3590 | 0.3066 / 0.3602 | 0.2849 / 0.3454 |
| ETTh2 | 336 | 0.3289 / 0.3849 | 0.3280 / 0.3883 | 0.3202 / 0.3786 |
| ETTh2 | 720 | 0.4210 / 0.4456 | 0.4281 / 0.4564 | 0.3928 / 0.4295 |
| weather | 96 | 0.1493 / 0.1986 | 0.1497 / 0.2005 | 0.1704 / 0.2237 |
| weather | 192 | 0.1910 / 0.2402 | 0.1914 / 0.2406 | 0.2111 / 0.2589 |
| weather | 336 | 0.2436 / 0.2799 | 0.2437 / 0.2821 | 0.2600 / 0.2942 |
| weather | 720 | 0.3225 / 0.3331 | 0.3219 / 0.3351 | 0.3331 / 0.3417 |

## Track C: Catastrophic Sensor Blackout — Virtual Sensing (30% & 50% Permanent Drop, MSE ↓ / $R^2$ ↑)

| Dataset | Blackout | DynaState-JEPA v2.0 (Ours) | ShuffleMTM |
|---|---|---:|---:|
| ETTh1 | 30pct | — | — |
| ETTh1 | 50pct | — | — |
| ETTh2 | 30pct | — | — |
| ETTh2 | 50pct | — | — |
| weather | 30pct | 0.4928 / 0.6064 | 0.6219 / 0.5032 |
| weather | 50pct | 0.5172 / 0.5294 | 0.6616 / 0.3980 |

## Track D-1: Silent Relational / Coupling Anomaly Detection (Strict AUROC ↑ / PR-AUC ↑)

| Dataset | DynaState-JEPA v2.0 (Ours) | ShuffleMTM |
|---|---:|---:|
| weather | 0.9951 / 0.9963 | 0.3057 / 0.3881 |

## Track F: Composite Standard MTSAD — Point/Contextual/Shape (Strict AUROC ↑ / PR-AUC ↑)

| Dataset | DynaState-JEPA v2.0 (Ours) | ShuffleMTM |
|---|---:|---:|
| weather | 0.8857 / 0.9041 | 0.7534 / 0.7176 |

## Track E: Real-World Multivariate Classification (Accuracy ↑ / Macro-F1 ↑)

| Dataset | DynaState-JEPA v2.0 (Ours) | ShuffleMTM |
|---|---:|---:|
| ETTh1 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| ETTh2 | 0.9861 / 0.9861 | 0.9557 / 0.9556 |
| weather | 0.9004 / 0.8999 | 0.8086 / 0.8086 |

## Efficiency Profile (Params, Peak VRAM MB, ms/step)

| Dataset | Model | Params | Peak VRAM (MB) | ms/step | Final Loss |
|---|---|---:|---:|---:|---:|
| ETTh1 | DynaState-JEPA v2.0 (Ours) | 1,888,500 | 1868.9 | 208.52 | 1.0649 |
| ETTh1 | ShuffleMTM | 537,100 | 468.0 | 31.47 | 0.7362 |
| ETTh2 | DynaState-JEPA v2.0 (Ours) | 1,888,500 | 1868.9 | 208.94 | 0.9966 |
| ETTh2 | ShuffleMTM | 537,100 | 468.0 | 30.31 | 0.7070 |
| weather | DynaState-JEPA v2.0 (Ours) | 1,888,500 | 5500.6 | 213.72 | 0.7502 |
| weather | ShuffleMTM | 537,100 | 1356.9 | 32.05 | 0.6440 |
