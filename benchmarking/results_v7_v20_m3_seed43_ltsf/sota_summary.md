# DynaState-JEPA v1.3 vs. SOTA Time-Series SSL Benchmark (Top-Venue LTSF Aligned, $L=336$)

## Track A: Unseen-Channel State Decoding (`OOD_var` $R^2$ ↑)

| Dataset | DynaState-JEPA v2.0 (Ours) |
|---|---:|
| ETTh1 | 0.0870 |
| synthetic | 0.3466 |

### Synthetic White-Box State Recovery ($R^2$ ↑) & Regime Accuracy (↑)

| Model | `s_slow` $R^2$ | `s_osc` $R^2$ | `s_fast` $R^2$ | Regime Acc | `OOD_var` $R^2$ | Eff. Rank |
|---|---:|---:|---:|---:|---:|---:|
| DynaState-JEPA v2.0 (Ours) | 0.5414 | 0.2385 | 0.0047 | 0.5328 | 0.3466 | 34.86 |

## Track B-1: Frozen Linear Probing (Flatten-Patch Head / TS2Vec Ridge, stride=1 Full Test, MSE ↓ / MAE ↓)

| Dataset | H | DynaState-JEPA v2.0 (Ours) |
|---|---:|---:|
| ETTh1 | 96 | 0.3687 / 0.3948 |
| ETTh1 | 192 | 0.4027 / 0.4148 |
| ETTh1 | 336 | 0.4066 / 0.4212 |
| ETTh1 | 720 | 0.4516 / 0.4611 |
| synthetic | 96 | 2.3367 / 1.1908 |
| synthetic | 192 | 2.5439 / 1.2417 |
| synthetic | 336 | 2.5250 / 1.2394 |
| synthetic | 720 | 2.5046 / 1.2382 |

## Track B-2: End-to-End Fine-Tuning (ShuffleMTM Protocol, stride=1 Full Test, MSE ↓ / MAE ↓)

| Dataset | H | DynaState-JEPA v2.0 (Ours) |
|---|---:|---:|
| ETTh1 | 96 | 0.3673 / 0.3970 |
| ETTh1 | 192 | 0.4080 / 0.4195 |
| ETTh1 | 336 | 0.4148 / 0.4313 |
| ETTh1 | 720 | 0.5307 / 0.5088 |
| synthetic | 96 | 2.3660 / 1.1981 |
| synthetic | 192 | 2.5486 / 1.2445 |
| synthetic | 336 | 2.4835 / 1.2334 |
| synthetic | 720 | 2.5061 / 1.2388 |

## Track C: Catastrophic Sensor Blackout — Virtual Sensing (30% & 50% Permanent Drop, MSE ↓ / $R^2$ ↑)

| Dataset | Blackout | DynaState-JEPA v2.0 (Ours) |
|---|---|---:|
| ETTh1 | 30pct | — |
| ETTh1 | 50pct | — |
| synthetic | 30pct | 0.4445 / 0.3596 |
| synthetic | 50pct | 0.5616 / 0.1740 |

## Track D-1: Silent Relational / Coupling Anomaly Detection (Strict AUROC ↑ / PR-AUC ↑)

| Dataset | DynaState-JEPA v2.0 (Ours) |
|---|---:|
| synthetic | 0.8365 / 0.8327 |

### Track D-2: Counterfactual Intervention `do(x_0 += +3.0)` on White-Box Causal Graph

| Model | Descendant Response | Non-Descendant Response | Causal Discrimination Ratio ↑ |
|---|---:|---:|---:|
| DynaState-JEPA v2.0 (Ours) | 0.0011 | 0.0009 | 1.238 |

## Efficiency Profile (Params, Peak VRAM MB, ms/step)

| Dataset | Model | Params | Peak VRAM (MB) | ms/step | Final Loss |
|---|---|---:|---:|---:|---:|
| ETTh1 | DynaState-JEPA v2.0 (Ours) | 1,760,352 | 750.3 | 179.46 | 0.3191 |
| synthetic | DynaState-JEPA v2.0 (Ours) | 1,760,352 | 1231.8 | 182.42 | 0.3809 |
