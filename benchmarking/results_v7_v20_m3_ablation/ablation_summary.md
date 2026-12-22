# DynaState-JEPA v2.0 Single-Flagship 6-Item Leave-One-Out Ablation Study

| Variant | ETTh1 LP 4H MSE ↓ | ETTh1 OOD $R^2$ ↑ | Synth. Eff.Rank ↑ | Synth. Regime ↑ | UEA 2-Set LP Acc ↑ | AD 2-Set AUROC / F1 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| DynaState-JEPA v2.0 (Full) | 0.4170 | 0.1103 | 46.83 | 0.4942 | 68.23% | 0.6359 / 0.3611 |
| w/o Causal Lag Graph | 0.4059 | 0.0825 | 37.97 | 0.3900 | 63.63% | 0.6391 / 0.3634 |
| w/o Multi-Slot & Subspace | 0.4258 | 0.1027 | 45.80 | 0.3784 | 66.64% | 0.6360 / 0.3626 |
| w/o Decoupled State Gate | 0.4106 | 0.0968 | 46.74 | 0.4440 | 68.07% | 0.6307 / 0.3598 |
| w/o Spectral Periodic Res. | 0.4098 | 0.1110 | 44.37 | 0.4595 | 67.29% | 0.6390 / 0.3628 |
| w/o Koopman & Disp. Prior | 0.4388 | 0.1760 | 38.19 | 0.4363 | 64.94% | 0.6299 / 0.3564 |
| w/o SIGReg (Anti-Collapse) | 0.4173 | 0.1736 | 21.85 | 0.4788 | 66.12% | 0.6411 / 0.3629 |
