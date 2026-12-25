# P1 Top-Venue SSL Highlights & 4-D Pareto Frontier Report (Protocol v8)

## 1A. Low-Label Forecasting Efficiency (Frozen LP Avg MSE ↓)

### ETTh1
| Model | 5pct | 10pct | 20pct | 100pct |
|---|---:|---:|---:|---:|
| dynastate_v2_2 | 0.4424 | 0.4335 | 0.4222 | 0.4109 |
| dynastate_v2_1 | 0.4418 | 0.4326 | 0.4207 | 0.4088 |
| dynastate_v2_1_random | 0.4503 | 0.4422 | 0.4280 | 0.4264 |
| tsjepa | 0.4241 | 0.4145 | 0.4077 | 0.4011 |
| shufflemtm | 0.4454 | 0.4378 | 0.4344 | 0.4183 |
| dlinear | 0.4612 | 0.4428 | 0.4370 | 0.4123 |

### weather
| Model | 5pct | 10pct | 20pct | 100pct |
|---|---:|---:|---:|---:|
| dynastate_v2_2 | 0.2343 | 0.2237 | 0.2182 | 0.2132 |
| dynastate_v2_1 | 0.2297 | 0.2186 | 0.2151 | 0.2108 |
| dynastate_v2_1_random | 0.2288 | 0.2213 | 0.2197 | 0.2143 |
| tsjepa | 0.2265 | 0.2167 | 0.2146 | 0.2088 |
| shufflemtm | 0.2234 | 0.2145 | 0.2118 | 0.2061 |
| dlinear | 0.2377 | 0.2314 | 0.2395 | 0.2217 |

## 1B. Low-Label UEA Classification Efficiency (Frozen LP Accuracy ↑)

### EthanolConcentration
| Model | 5pct | 10pct | 20pct | 100pct |
|---|---:|---:|---:|---:|
| dynastate_v2_2 | 32.70% | 30.80% | 31.56% | 58.94% |
| dynastate_v2_1 | 31.56% | 36.12% | 36.88% | 57.41% |
| dynastate_v2_1_random | 31.56% | 28.52% | 35.74% | 57.79% |
| tsjepa | 31.56% | 35.74% | 42.21% | 73.38% |
| shufflemtm | 30.04% | 26.62% | 36.88% | 51.71% |

### FaceDetection
| Model | 5pct | 10pct | 20pct | 100pct |
|---|---:|---:|---:|---:|
| dynastate_v2_2 | 53.26% | 54.17% | 55.19% | 56.19% |
| dynastate_v2_1 | 52.75% | 52.61% | 54.26% | 55.79% |
| dynastate_v2_1_random | 52.92% | 53.63% | 52.78% | 55.59% |
| tsjepa | 52.16% | 51.62% | 55.42% | 57.12% |
| shufflemtm | 49.80% | 50.99% | 49.77% | 52.36% |

### SpokenArabicDigits
| Model | 5pct | 10pct | 20pct | 100pct |
|---|---:|---:|---:|---:|
| dynastate_v2_2 | 81.40% | 84.54% | 86.86% | 91.77% |
| dynastate_v2_1 | 79.17% | 84.81% | 87.36% | 91.86% |
| dynastate_v2_1_random | 78.44% | 83.54% | 85.54% | 89.59% |
| tsjepa | 78.17% | 79.63% | 84.45% | 88.86% |
| shufflemtm | 72.03% | 77.99% | 83.17% | 89.95% |

### UWaveGestureLibrary
| Model | 5pct | 10pct | 20pct | 100pct |
|---|---:|---:|---:|---:|
| dynastate_v2_2 | 48.44% | 48.44% | 54.69% | 77.19% |
| dynastate_v2_1 | 48.75% | 48.75% | 53.44% | 74.38% |
| dynastate_v2_1_random | 42.19% | 42.19% | 45.94% | 71.56% |
| tsjepa | 46.88% | 46.88% | 51.56% | 69.06% |
| shufflemtm | 46.56% | 46.56% | 52.50% | 62.50% |

## 2. Cross-Domain & Cross-Channel-Count Transfer (LP / FT Avg MSE ↓)

| Transfer Pair | dynastate_v2_2 | dynastate_v2_1 | dynastate_v2_1_random | tsjepa | shufflemtm |
|---|---:|---:|---:|---:|---:|
| ETTh2 -> ETTh1 | 0.4161 / 0.4209 | 0.4114 / 0.4157 | 0.4186 / 0.4142 | 0.4042 / 0.4072 | 0.4226 / 0.4197 |
| ETTh1 -> ETTh2 | 0.3352 / 0.3363 | 0.3289 / 0.3315 | 0.3394 / 0.3279 | 0.3252 / 0.3263 | 0.3335 / 0.3371 |
| weather -> ETTh1 | 0.4152 / 0.4189 | 0.4140 / 0.4169 | 0.4186 / 0.4142 | 0.4108 / 0.4138 | 0.4128 / 0.4114 |
| electricity -> ETTh2 | 0.3450 / 0.3424 | 0.3328 / 0.3287 | 0.3394 / 0.3279 | 0.3245 / 0.3251 | 0.3420 / 0.3455 |

## 3. Multi-Step Autoregressive Rollout Stability (Cumulative MSE ↓, step=24)

### synthetic
| Model | K=1 | K=2 | K=4 | K=8 | K=16 |
|---|---:|---:|---:|---:|---:|
| dynastate_v2_2 | 2.4688 | 5.3064 | 11.5692 | 24.4545 | 49.8570 |
| dynastate_v2_1 | 2.4600 | 5.2990 | 11.5653 | 24.4046 | 49.4206 |
| dynastate_v2_1_random | 2.5427 | 5.4757 | 11.9474 | 25.1480 | 50.3588 |
| tsjepa | 2.3645 | 5.0296 | 10.8545 | 22.9836 | 47.5722 |
| shufflemtm | 2.6401 | 5.6718 | 12.1838 | 25.2347 | 50.4151 |
| dlinear | 2.6013 | 5.7167 | 12.5689 | 24.9287 | 46.7182 |

### weather
| Model | K=1 | K=2 | K=4 | K=8 | K=16 |
|---|---:|---:|---:|---:|---:|
| dynastate_v2_2 | 0.1236 | 0.2975 | 0.7742 | 2.0030 | 5.1001 |
| dynastate_v2_1 | 0.1185 | 0.2824 | 0.7078 | 1.7825 | 4.6594 |
| dynastate_v2_1_random | 0.1198 | 0.2887 | 0.7287 | 1.8285 | 4.6775 |
| tsjepa | 0.1272 | 0.2917 | 0.7386 | 1.8849 | 5.0797 |
| shufflemtm | 0.1591 | 0.3954 | 1.1012 | 3.4872 | 13.1084 |
| dlinear | 0.1278 | 0.3124 | 0.8124 | 2.0548 | 5.4273 |

### ETTh1
| Model | K=1 | K=2 | K=4 | K=8 | K=16 |
|---|---:|---:|---:|---:|---:|
| dynastate_v2_2 | 0.3932 | 0.8316 | 1.8417 | 4.2643 | 10.1839 |
| dynastate_v2_1 | 0.3787 | 0.8012 | 1.7527 | 3.9797 | 9.5888 |
| dynastate_v2_1_random | 0.4024 | 0.8568 | 1.9445 | 4.7638 | 12.3810 |
| tsjepa | 0.3881 | 0.8211 | 1.7985 | 4.1541 | 10.3719 |
| shufflemtm | 0.4137 | 0.9006 | 2.1286 | 5.4361 | 16.8153 |
| dlinear | 0.4009 | 0.8464 | 1.8969 | 4.5925 | 12.0374 |

## 4. 4-Dimensional Pareto Frontier Summary (Single Unified Model)

| Model | LTSF FT MSE ↓ | UEA LP Acc ↑ | MTSAD Native AUROC ↑ | World-Model Blackout $R^2$ ↑ |
|---|---:|---:|---:|---:|
| dynastate_v2_0 | 0.7348 | 64.89% | 0.5930 | 0.2721 |
| dynastate_v2_1 | 0.7294 | 63.72% | 0.6032 | 0.2540 |
| dynastate_v2_1_random | 0.7288 | 63.14% | 0.5867 | 0.1661 |
| dynastate_v2_2 | 0.7315 | 64.81% | 0.6291 | 0.2815 |
| shufflemtm | 0.7443 | 60.06% | 0.5869 | 0.2912 |
| tfc | 0.7734 | 53.75% | 0.6010 | -0.2473 |
| timesiam | 0.7602 | 59.61% | 0.5837 | 0.2753 |
| ts2vec | 2.4131 | 64.04% | 0.6483 | 0.2225 |
| tsjepa | 0.7332 | 64.44% | 0.5810 | 0.1973 |
| tsjepa_random | 0.7333 | 62.42% | 0.5826 | 0.2555 |

