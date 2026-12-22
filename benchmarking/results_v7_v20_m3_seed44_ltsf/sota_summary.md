# DynaState-JEPA v1.3 vs. SOTA Time-Series SSL Benchmark (Top-Venue LTSF Aligned, $L=336$)

## Track A: Unseen-Channel State Decoding (`OOD_var` $R^2$ ↑)

| Dataset | DynaState-JEPA v2.0 (Ours) |
|---|---:|
| ETTh1 | 0.0190 |
| synthetic | 0.1984 |

### Synthetic White-Box State Recovery ($R^2$ ↑) & Regime Accuracy (↑)

| Model | `s_slow` $R^2$ | `s_osc` $R^2$ | `s_fast` $R^2$ | Regime Acc | `OOD_var` $R^2$ | Eff. Rank |
|---|---:|---:|---:|---:|---:|---:|
| DynaState-JEPA v2.0 (Ours) | -0.1576 | 0.6043 | 0.1454 | 0.4595 | 0.1984 | 40.67 |

## Track B-1: Frozen Linear Probing (Flatten-Patch Head / TS2Vec Ridge, stride=1 Full Test, MSE ↓ / MAE ↓)

| Dataset | H | DynaState-JEPA v2.0 (Ours) |
|---|---:|---:|
| ETTh1 | 96 | 0.3693 / 0.3956 |
| ETTh1 | 192 | 0.3987 / 0.4129 |
| ETTh1 | 336 | 0.4184 / 0.4315 |
| ETTh1 | 720 | 0.4719 / 0.4734 |
| synthetic | 96 | 2.1283 / 1.1471 |
| synthetic | 192 | 2.1560 / 1.1551 |
| synthetic | 336 | 2.1670 / 1.1570 |
| synthetic | 720 | 2.1581 / 1.1538 |

## Track B-2: End-to-End Fine-Tuning (ShuffleMTM Protocol, stride=1 Full Test, MSE ↓ / MAE ↓)

| Dataset | H | DynaState-JEPA v2.0 (Ours) |
|---|---:|---:|
| ETTh1 | 96 | 0.3763 / 0.3993 |
| ETTh1 | 192 | 0.4220 / 0.4328 |
| ETTh1 | 336 | 0.4471 / 0.4526 |
| ETTh1 | 720 | 0.4756 / 0.4791 |
| synthetic | 96 | 2.1351 / 1.1483 |
| synthetic | 192 | 2.1673 / 1.1573 |
| synthetic | 336 | 2.1776 / 1.1610 |
| synthetic | 720 | 2.1476 / 1.1515 |

## Track C: Catastrophic Sensor Blackout — Virtual Sensing (30% & 50% Permanent Drop, MSE ↓ / $R^2$ ↑)

| Dataset | Blackout | DynaState-JEPA v2.0 (Ours) |
|---|---|---:|
| ETTh1 | 30pct | — |
| ETTh1 | 50pct | — |
| synthetic | 30pct | 0.3520 / 0.1699 |
| synthetic | 50pct | 0.2973 / 0.2630 |

## Track D-1: Silent Relational / Coupling Anomaly Detection (Strict AUROC ↑ / PR-AUC ↑)

| Dataset | DynaState-JEPA v2.0 (Ours) |
|---|---:|
| synthetic | 0.9070 / 0.9048 |

### Track D-2: Counterfactual Intervention `do(x_0 += +3.0)` on White-Box Causal Graph

| Model | Descendant Response | Non-Descendant Response | Causal Discrimination Ratio ↑ |
|---|---:|---:|---:|
| DynaState-JEPA v2.0 (Ours) | 0.0020 | 0.0021 | 0.986 |

## Efficiency Profile (Params, Peak VRAM MB, ms/step)

| Dataset | Model | Params | Peak VRAM (MB) | ms/step | Final Loss |
|---|---|---:|---:|---:|---:|
| ETTh1 | DynaState-JEPA v2.0 (Ours) | 1,760,352 | 749.0 | 180.37 | 0.3306 |
| synthetic | DynaState-JEPA v2.0 (Ours) | 1,760,352 | 1231.8 | 180.95 | 0.4427 |
