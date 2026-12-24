# Protocol v8 — 3-Seed Multi-Seed Statistical Summary (Seeds 42, 43, 44)

## 1. LTSF 3-Seed Mean ± Std (4H Avg MSE ↓, `weather`, `ETTh1`, `synthetic`)

### weather
| Model | Frozen LP 4H MSE (Mean ± Std) | E2E FT 4H MSE (Mean ± Std) | `OOD_var` $R^2$ (Mean ± Std) |
|---|---:|---:|---:|
| `dynastate_v2_1` | 0.2353 ± 0.0009 | 0.2283 ± 0.0005 | 0.4083 ± 0.0883 |
| `dynastate_v2_1_random` | 0.2372 ± 0.0003 | 0.2297 ± 0.0008 | 0.4144 ± 0.0838 |
| `tsjepa` | 0.2326 ± 0.0009 | 0.2287 ± 0.0006 | 0.4175 ± 0.0889 |
| `tsjepa_random` | 0.2421 ± 0.0001 | 0.2283 ± 0.0003 | 0.3889 ± 0.0839 |
| `shufflemtm` | 0.2323 ± 0.0006 | 0.2308 ± 0.0026 | 0.4280 ± 0.0728 |
| `dlinear` | 0.2496 ± 0.0044 | 0.2496 ± 0.0044 | — |
| `revin_dlinear` | 0.2477 ± 0.0010 | 0.2477 ± 0.0010 | — |

### ETTh1
| Model | Frozen LP 4H MSE (Mean ± Std) | E2E FT 4H MSE (Mean ± Std) | `OOD_var` $R^2$ (Mean ± Std) |
|---|---:|---:|---:|
| `dynastate_v2_1` | 0.4134 ± 0.0044 | 0.4081 ± 0.0059 | 0.0953 ± 0.0738 |
| `dynastate_v2_1_random` | 0.4101 ± 0.0017 | 0.4126 ± 0.0048 | 0.0987 ± 0.0511 |
| `tsjepa` | 0.4040 ± 0.0027 | 0.4029 ± 0.0040 | 0.1529 ± 0.0999 |
| `tsjepa_random` | 0.4064 ± 0.0076 | 0.4065 ± 0.0037 | 0.1352 ± 0.0288 |
| `shufflemtm` | 0.4289 ± 0.0099 | 0.4186 ± 0.0028 | 0.1334 ± 0.0431 |
| `dlinear` | 0.4347 ± 0.0034 | 0.4347 ± 0.0034 | — |
| `revin_dlinear` | 0.4046 ± 0.0026 | 0.4046 ± 0.0026 | — |

### synthetic
| Model | Frozen LP 4H MSE (Mean ± Std) | E2E FT 4H MSE (Mean ± Std) | `OOD_var` $R^2$ (Mean ± Std) |
|---|---:|---:|---:|
| `dynastate_v2_1` | 2.8770 ± 0.0115 | 2.8478 ± 0.0004 | 0.1392 ± 0.0328 |
| `dynastate_v2_1_random` | 2.8827 ± 0.0286 | 2.8601 ± 0.0041 | 0.1603 ± 0.0378 |
| `tsjepa` | 2.8457 ± 0.0169 | 2.8401 ± 0.0117 | 0.2144 ± 0.0359 |
| `tsjepa_random` | 2.8537 ± 0.0144 | 2.8447 ± 0.0048 | 0.1704 ± 0.0342 |
| `shufflemtm` | 2.9107 ± 0.0192 | 2.9071 ± 0.0151 | 0.2051 ± 0.0414 |
| `dlinear` | 2.6192 ± 0.0128 | 2.6192 ± 0.0128 | — |
| `revin_dlinear` | 2.9181 ± 0.0148 | 2.9181 ± 0.0148 | — |

## 2. UEA 10 Classification 3-Seed Mean ± Std (10-Dataset Avg Accuracy ↑)

| Model | Frozen LP 10-DS Avg Acc | Pure Neural LP 10-DS Avg Acc | E2E FT 10-DS Avg Acc |
|---|---:|---:|---:|
| `dynastate_v2_1` | 64.06% ± 0.44% | 63.38% ± 0.29% | 55.35% ± 0.56% |
| `dynastate_v2_1_random` | 62.99% ± 0.13% | 61.89% ± 0.22% | 56.75% ± 1.18% |
| `tsjepa` | 63.32% ± 1.01% | 63.32% ± 1.01% | 55.38% ± 0.11% |
| `shufflemtm` | 59.71% ± 0.62% | 59.71% ± 0.62% | 54.49% ± 0.81% |
| `ts2vec` | 64.90% ± 1.39% | 64.90% ± 1.39% | 64.01% ± 0.64% |

## 3. MTSAD 5 Anomaly Detection 3-Seed Mean ± Std (5-Dataset Avg)

| Model | Native Zero-Head AUROC ↑ | Native VUS-PR ↑ | Combined AUROC ↑ | Combined VUS-PR ↑ | Combined PA-F1 ↑ |
|---|---:|---:|---:|---:|---:|
| `dynastate_v2_1` | 0.6016 ± 0.0101 | 0.1997 ± 0.0076 | 0.6469 ± 0.0066 | 0.3266 ± 0.0018 | 0.8459 ± 0.0070 |
| `dynastate_v2_1_random` | 0.5735 ± 0.0295 | 0.2271 ± 0.0572 | 0.6517 ± 0.0046 | 0.3259 ± 0.0031 | 0.8577 ± 0.0006 |
| `tsjepa` | 0.5840 ± 0.0058 | 0.1958 ± 0.0176 | 0.6364 ± 0.0071 | 0.3221 ± 0.0037 | 0.8417 ± 0.0029 |
| `shufflemtm` | 0.5831 ± 0.0035 | 0.1997 ± 0.0024 | 0.6322 ± 0.0059 | 0.3220 ± 0.0041 | 0.8491 ± 0.0051 |
| `ts2vec` | 0.6557 ± 0.0066 | 0.3243 ± 0.0087 | 0.6719 ± 0.0028 | 0.3272 ± 0.0028 | 0.7986 ± 0.0174 |
