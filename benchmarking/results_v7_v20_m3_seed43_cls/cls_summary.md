# Standard Multivariate Time-Series Classification Benchmark (UEA 10 Archive)

## 1. Frozen Linear Probing (Accuracy ↑ / Macro-F1 ↑)

| Dataset | C / L / Classes | DynaState-JEPA v2.0 (Ours) |
|---|---|---:|
| EthanolConcentration | 3 / 384 / 4 | 52.85% / 51.89% |
| Handwriting | 3 / 156 / 26 | 23.06% / 19.99% |
| PEMS-SF | 963 / 144 / 7 | 86.13% / 85.67% |
| SpokenArabicDigits | 13 / 96 / 10 | 90.31% / 90.31% |
| UWaveGestureLibrary | 3 / 312 / 8 | 74.06% / 72.98% |
| **Average Accuracy** | — | **65.28%** |

## 2. End-to-End Fine-Tuning (Accuracy ↑ / Macro-F1 ↑)

| Dataset | C / L / Classes | DynaState-JEPA v2.0 (Ours) |
|---|---|---:|
| EthanolConcentration | 3 / 384 / 4 | 24.71% / 17.14% |
| Handwriting | 3 / 156 / 26 | 14.82% / 10.96% |
| PEMS-SF | 963 / 144 / 7 | 64.16% / 57.48% |
| SpokenArabicDigits | 13 / 96 / 10 | 86.58% / 86.74% |
| UWaveGestureLibrary | 3 / 312 / 8 | 65.94% / 64.78% |
| **Average Accuracy** | — | **51.24%** |
