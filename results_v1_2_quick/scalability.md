# DynaState-JEPA v1.2 attention scalability

Forward and backward on `cpu` with B=1, P=16, width=128, k=8, and W=3.
CUDA uses FP16 autocast. The benchmark reports allocated CUDA memory in MiB.

| Channels | Attention | Step (ms) | Peak CUDA (MiB) |
|---:|---|---:|---:|
| 12 | DynaState-JEPA sparse lag graph | 11.08 | N/A |
| 12 | Dense spatiotemporal | 1.62 | N/A |
| 21 | DynaState-JEPA sparse lag graph | 13.49 | N/A |
| 21 | Dense spatiotemporal | 3.14 | N/A |
