# Standard Multivariate Time-Series Anomaly Detection Benchmark (SMD / MSL / SMAP / PSM / SWaT)

## 1. Strict Point-Wise AUROC ↑ / PR-AUC ↑ (Zero Point-Adjustment Inflation)

| Dataset | C / Test Len / Anom% | DynaState-JEPA v2.0 (Ours) |
|---|---|---:|
| SMD | 38 / 708420 / 4.2% | 0.6552 / 0.1346 |
| MSL | 55 / 73729 / 10.5% | 0.5704 / 0.1588 |
| SMAP | 25 / 427617 / 12.8% | 0.4708 / 0.1258 |
| PSM | 25 / 87841 / 27.8% | 0.6827 / 0.5112 |
| SWaT | 51 / 449919 / 12.1% | 0.8238 / 0.6836 |
| **Average AUROC** | — | **0.6406** |

## 2. Strict Point-Wise Best-F1 ↑ / Legacy PA-F1 ↑

| Dataset | DynaState-JEPA v2.0 (Ours) |
|---|---:|
| SMD | 0.2207 / 0.7891 |
| MSL | 0.2054 / 0.8786 |
| SMAP | 0.2297 / 0.6950 |
| PSM | 0.4891 / 0.9267 |
| SWaT | 0.7071 / 0.8366 |
| **Average Point-F1 / PA-F1** | **0.3704 / 0.8252** |
