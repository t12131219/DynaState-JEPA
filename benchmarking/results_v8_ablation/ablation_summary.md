# DynaState-JEPA v2.1 — Protocol v8 Leave-One-Out 6-Item Ablation Study

| Variant | Weather FT MSE ↓ | ETTh1 FT MSE ↓ | Synth. $s_{\text{slow}}$ $R^2$ ↑ | Synth. Eff.Rank ↑ | UEA 2-Set LP (Pure Neural) ↑ | AD 2-Set Native AUROC / VUS-PR ↑ |
|---|---:|---:|---:|---:|---:|---:|
| DynaState-JEPA v2.1 (Full) | 0.2284 | 0.4078 | +0.1938 | 42.96 | 83.12% (81.29%) | 0.5418 / 0.1452 |
| w/o SIGReg (Anti-Collapse) | 0.2270 | 0.4130 | +0.2667 | 19.94 | 83.07% (83.15%) | 0.5695 / 0.1476 |
| w/o Causal Lag Graph | 0.2309 | 0.4001 | +0.3126 | 32.94 | 82.20% (80.66%) | 0.5104 / 0.1353 |
| w/o Decoupled State Gate | 0.2282 | 0.4068 | +0.1673 | 42.30 | 82.14% (81.93%) | 0.5494 / 0.1456 |
| w/o Koopman & Disp. Prior | 0.2306 | 0.4090 | +0.1393 | 38.76 | 81.26% (80.62%) | 0.5521 / 0.1487 |
| w/o Spectral Periodic Res. | 0.2272 | 0.4096 | +0.1959 | 44.12 | 83.94% (83.67%) | 0.5342 / 0.1393 |
| Single-Slot PMA ($M_s=1$) | 0.2295 | 0.4073 | -0.0676 | 39.67 | 83.47% (82.47%) | 0.5199 / 0.1387 |
