# DynaState-JEPA v1.2 attention scalability

Forward and backward on `cuda` with B=8, P=16, width=128, k=8, and W=3.
CUDA uses FP16 autocast. The benchmark reports allocated CUDA memory in MiB.

| Channels | Attention | Step (ms) | Peak CUDA (MiB) |
|---:|---|---:|---:|
| 12 | DynaState-JEPA sparse lag graph | 23.07 | 53.80 |
| 12 | Dense spatiotemporal | 2.23 | 25.39 |
| 21 | DynaState-JEPA sparse lag graph | 24.49 | 81.69 |
| 21 | Dense spatiotemporal | 2.13 | 38.22 |
| 64 | DynaState-JEPA sparse lag graph | 23.58 | 214.61 |
| 64 | Dense spatiotemporal | 5.54 | 159.72 |
| 128 | DynaState-JEPA sparse lag graph | 23.39 | 412.53 |
| 128 | Dense spatiotemporal | 22.34 | 544.79 |
| 321 | DynaState-JEPA sparse lag graph | 26.03 | 1018.37 |
| 321 | Dense spatiotemporal | 186.84 | 3174.23 |
| 862 | DynaState-JEPA sparse lag graph | 48.42 | 2689.91 |
| 862 | Dense spatiotemporal | OOM | OOM |
