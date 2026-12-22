# Standard Multivariate Time-Series Anomaly Detection Benchmark (SMD / MSL / SMAP / PSM / SWaT)

## 1. Strict Point-Wise AUROC ↑ / PR-AUC ↑ (Zero Point-Adjustment Inflation)

| Dataset | C / Test Len / Anom% | DynaState-JEPA v2.0 (Ours) |
|---|---|---:|
| SMD | 38 / 708420 / 4.2% | 0.6632 / 0.1338 |
| MSL | 55 / 73729 / 10.5% | 0.5664 / 0.1568 |
| SMAP | 25 / 427617 / 12.8% | 0.4543 / 0.1239 |
| PSM | 25 / 87841 / 27.8% | 0.6370 / 0.4896 |
| SWaT | 51 / 449919 / 12.1% | 0.8240 / 0.6847 |
| **Average AUROC** | — | **0.6290** |

## 2. Strict Point-Wise Best-F1 ↑ / Legacy PA-F1 ↑

| Dataset | DynaState-JEPA v2.0 (Ours) |
|---|---:|
| SMD | 0.2170 / 0.7858 |
| MSL | 0.2043 / 0.8751 |
| SMAP | 0.2316 / 0.7682 |
| PSM | 0.4541 / 0.9236 |
| SWaT | 0.7083 / 0.8346 |
| **Average Point-F1 / PA-F1** | **0.3631 / 0.8375** |
