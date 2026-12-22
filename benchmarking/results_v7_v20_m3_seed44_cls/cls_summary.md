# Standard Multivariate Time-Series Classification Benchmark (UEA 10 Archive)

## 1. Frozen Linear Probing (Accuracy ↑ / Macro-F1 ↑)

| Dataset | C / L / Classes | DynaState-JEPA v2.0 (Ours) |
|---|---|---:|
| EthanolConcentration | 3 / 384 / 4 | 55.13% / 54.93% |
| Handwriting | 3 / 156 / 26 | 19.41% / 17.72% |
| PEMS-SF | 963 / 144 / 7 | 80.35% / 79.85% |
| SpokenArabicDigits | 13 / 96 / 10 | 90.54% / 90.49% |
| UWaveGestureLibrary | 3 / 312 / 8 | 74.69% / 74.19% |
| **Average Accuracy** | — | **64.02%** |

## 2. End-to-End Fine-Tuning (Accuracy ↑ / Macro-F1 ↑)

| Dataset | C / L / Classes | DynaState-JEPA v2.0 (Ours) |
|---|---|---:|
| EthanolConcentration | 3 / 384 / 4 | 26.62% / 18.35% |
| Handwriting | 3 / 156 / 26 | 15.18% / 12.94% |
| PEMS-SF | 963 / 144 / 7 | 72.25% / 68.68% |
| SpokenArabicDigits | 13 / 96 / 10 | 80.35% / 79.29% |
| UWaveGestureLibrary | 3 / 312 / 8 | 67.81% / 66.86% |
| **Average Accuracy** | — | **52.44%** |
