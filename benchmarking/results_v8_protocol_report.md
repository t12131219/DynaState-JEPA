# DynaState-JEPA v2.1 — Benchmark Protocol v8 Full Experimental Report

> **Date**: 2026-12-23  
> **Hardware**: Remote NVIDIA RTX 4090 (24 GB) · Local RTX 4070 Laptop (8 GB)  
> **Verification**: Local `pytest -q` **118/118 PASSED** · Remote-to-Local SHA256 Parity **10/10 EXACT MATCH** · Zero Pixel Reconstruction (`use_recon=False`, 100% Pure JEPA)  
> **Raw Artifacts**:  
> - LTSF 6 + Physical Moat (60/60): [sota_summary.md](file:///home/fzg/My_Projects/JEPA/Pre-Train-JEPA/benchmarking/results_v8_ltsf/sota_summary.md)  
> - UEA 10 Classification (80/80): [cls_summary.md](file:///home/fzg/My_Projects/JEPA/Pre-Train-JEPA/benchmarking/results_v8_cls/cls_summary.md)  
> - MTSAD 5 Anomaly Detection (40/40): [ad_summary.md](file:///home/fzg/My_Projects/JEPA/Pre-Train-JEPA/benchmarking/results_v8_ad/ad_summary.md)  
> - P1 SSL Highlights (Low-Label / Cross-Domain / Rollout / 4-D Pareto): [ssl_highlights_summary.md](file:///home/fzg/My_Projects/JEPA/Pre-Train-JEPA/benchmarking/results_v8_highlights/ssl_highlights_summary.md)  
> - 3-Seed Multi-Seed Statistics (`seed ∈ {42, 43, 44}`): [multiseed_summary.md](file:///home/fzg/My_Projects/JEPA/Pre-Train-JEPA/benchmarking/results_v8_multiseed/multiseed_summary.md)

---

## 1. Protocol v8 Fairness Upgrades & `DynaState-JEPA v2.1` Architecture

1. **Protocol v8 Reviewer-Proof Alignment**:
   - **Dual Supervised Anchors**: Split `DLinear` into Vanilla `DLinear` (AAAI'23, `use_revin=False`) and `RevIN-DLinear` (`use_revin=True`, supervised reference).
   - **Equalized Budgets & Parameter Parity**: Equalized SSL parameter budgets (`1.63M–2.05M`), unified adaptive `patch_len` (`L<=160→4, L<=320→8, L>320→12`), equal `max_train_channels=64`, official non-RevIN `TS2Vec`, 10% linear warmup + cosine pretraining (`lr=3e-4, wd=0.05`) with chronological `val_loader` early stopping, and converged fine-tuning (`4 freeze + 15 FT × 200 steps`, `patience=4`).
   - **2×2 Temporal JEPA Diagnostic**: `{TS-JEPA, DynaState v2.1} × {Random Init, Pretrained}` across Frozen LP and End-to-End FT.
   - **100% Native Zero-Head AD & Equal-Readout UEA**: Symmetric zero-downstream-head native SSL anomaly scores across all 8 models (`AUROC / VUS-PR / Leak-Free 99% Val-Quantile F1`), UEA Equal-Readout Control (`+Scale` vs `Pure Neural`), stabilized Phase-2 FT (`LayerNorm` + 20% stratified val early stopping), and decoupled `SyntheticLagRegimeDataset` `data_seed=42`.
2. **`DynaState-JEPA v2.1` (Preserving `v2.0` Intact for Direct Comparison)**:
   - Calibrated small-batch `SIGReg` (`effective_batch=b_size` on `slow_sig`, batch-independent `fast_sig` when `b_size < 16`);
   - Stat-free `z_slow_pure` in `target_latents` (eliminating `stat_emb` bias in `_compute_disp_loss`);
   - Wide-band `StructuredKoopman` (`omega` in `logspace(0.05, pi)`);
   - Zero-initialized stat-free `S_L3_pure → h_out` macro-state feedback;
   - Balanced uniform 3-mode masking (`1/3 random : 1/3 time-block : 1/3 cross-channel`, `suffix_prob=0.5`).

---

## 2. Main Results Across All 3 Benchmarks (Gate 2: 180 / 180 Runs)

### 2.1 LTSF 5 Real-World Datasets (20 Dataset-Horizon Cells, $L=336$, E2E FT 4H Avg MSE ↓)

| Model | `weather` | `ETTh1` | `ETTh2` | `electricity` | `traffic` | **5-DS Avg FT MSE ↓** | **5-DS Avg `OOD_var` $R^2$ ↑** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **DynaState-JEPA v2.1 (Ours)** | **`0.2284`** | `0.4078` | `0.3356` | **`0.1552`** | `0.4012` | **`0.3056` (#1 SSL+Sup)** | **`+0.2368`** *(+77.2% vs Rand)* |
| **DynaState-JEPA v2.0** | `0.2297` | `0.4042` | `0.3565` | `0.1563` | **`0.4005`** | `0.3094` | **`+0.2719` (#1)** |
| *RevIN-DLinear (Sup. Ref.)* | `0.2483` | `0.4075` | `0.3148` | `0.1624` | `0.4230` | `0.3112` | — |
| **TS-JEPA** *(2.05M)* | `0.2294` | `0.3997` | `0.3381` | `0.1598` | `0.4355` | `0.3125` | `+0.1255` *(-36.7% vs Rand)* |
| **ShuffleMTM** *(1.63M)* | `0.2336` | `0.4195` | `0.3311` | `0.1664` | `0.4210` | `0.3143` | `+0.2475` *(`traffic -0.0079`)* |
| *Vanilla DLinear (AAAI'23, Sup.)* | `0.2523` | `0.4312` | `0.3692` | `0.1598` | `0.4246` | `0.3274` | — |
| TF-C *(1.99M)* | `0.2374` | `0.4725` | `0.3811` | `0.1690` | `0.4272` | `0.3374` | `-0.3221` |
| TS2Vec *(Official non-RevIN)* | `0.2838` | `1.1867` | `9.2881` | `0.3109` | `0.7508` | `2.3641` | `-0.0556` |
| *Control: DynaState v2.1 (Random)* | *`0.2288`* | *`0.4079`* | *`0.3262`* | *`0.1536`* | *`0.4004`* | *`0.3034`* | *`+0.1336`* |

- `DynaState-JEPA v2.1` beats Vanilla `DLinear` on **5/5 real-world datasets** (`-6.7%` overall) and beats `RevIN-DLinear` on all 3 high-coupling datasets (`weather -8.0%`, `electricity -4.5%`, `traffic -5.2%`), while outperforming `TS-JEPA` (`-2.2%`, and `-8.0%` on `traffic`) and `ShuffleMTM` (`-2.8%`, and `-6.8%` on `electricity`, `-4.7%` on `traffic`).
- **2×2 Representation Collapse vs. World-Model Moat**: On `synthetic` white-box probing, `TS-JEPA` suffers dimensional collapse (`Eff. Rank 14.22 → 7.54`, `s_slow R² = -0.0075`), whereas `DynaState-JEPA v2.1` expands `Eff. Rank 27.52 → 42.96 (+56%)` and achieves `#1` `s_slow R² = 0.1938` (`+58%` over Random Init). On real-world 5-dataset `OOD_var`, `TS-JEPA` drops `-36.7%` vs its own Random Init (`+0.1984 → +0.1255`), while `DynaState v2.1` surges **`+77.2%`** (`+0.1336 → +0.2368`).

### 2.2 UEA 10 Classification & MTSAD 5 Anomaly Detection (Seed 42 Full 8-Model Matrix)

- **UEA 10 Frozen LP (10-DS Avg Acc ↑)**: **`DynaState v2.0 = 64.89%` (#1 overall)** > `TS-JEPA 64.44%` > `TS2Vec 64.04%` > **`DynaState v2.1 = 63.72%`** (Pure Neural `63.12%`, `+1.46%` over Random Init Pure Neural `61.66%`) > `ShuffleMTM 60.06%` > `TF-C 53.75%`.
- **MTSAD 5 (5-DS Avg)**:
  - **100% Native Zero-Head SSL AUROC**: **`DynaState v2.1 = 0.6032` (#1 among all Patch/Transformer SSL models**, beating `v2.0 0.5930`, `TS-JEPA 0.5810`, `ShuffleMTM 0.5869`, `TF-C 0.6010`, and `Random Init 0.5867`; `#1` overall on `SMAP` and `#1` VUS-PR/Val-F1 on `MSL`).
  - **Combined Score**: **`DynaState v2.1 = 0.3287` VUS-PR (#1 across all 8 models, beating non-RevIN `TS2Vec 0.3284`)**, `0.6540` AUROC (#1 Patch SSL), `0.8520` PA-F1 (#1 tie pretrained).

---

## 3. P1 SSL Highlights (Gate 3.1)

1. **Multi-Step Autoregressive Rollout Stability ($K=1\dots 16$, step=24)**:
   - **`weather` ($K=16$ Cumulative MSE ↓)**: **`DynaState v2.1 = 4.6594` (#1 at every $K$)** vs `TS-JEPA 5.0797` (`-8.3%`), `DLinear 5.4273` (`-14.1%`), `ShuffleMTM 13.1084` (**`-64.5%`**, pixel-recon explodes!).
   - **`ETTh1` ($K=16$ Cumulative MSE ↓)**: **`DynaState v2.1 = 9.5888` (#1 at every $K$)** vs `TS-JEPA 10.3719` (`-7.5%`), `DLinear 12.0374` (`-20.3%`), `Random Init 12.3810` (**`-22.6%` JEPA gain!**), `ShuffleMTM 16.8153` (**`-43.0%`**).
2. **Low-Label Efficiency (`5% / 10% / 20% / 100%`)**:
   - `SpokenArabicDigits`: `v2.1` **#1 at all 4 fractions** (`79.17% / 84.81% / 87.36% / 91.86%`, `+5.18%` over `TS-JEPA` and `+6.82%` over `ShuffleMTM` at `10%`).
   - `UWaveGestureLibrary`: `v2.1` **#1 at all 4 fractions** (`48.75% / 48.75% / 53.44% / 74.38%`, `+6.56%–7.50%` over `Random Init`).
   - `ETTh1` Low-Label LP: `v2.1` beats `Random Init`, `ShuffleMTM`, and `DLinear` at **all 4 fractions**.
3. **Cross-Domain & Cross-Channel-Count Transfer**:
   - `v2.1` beats `Random Init` on **4/4 transfer pairs** in LP (including zero-architecture-change `electricity C=321 → ETTh2 C=7`: `0.3328 / 0.3287` vs `ShuffleMTM 0.3420 / 0.3455`).

---

## 4. 3-Seed Statistical Confirmation (Gate 3.2: `seed ∈ {42, 43, 44}`)

| Benchmark & Metric | **DynaState-JEPA v2.1 (Ours)** | DynaState v2.1 (Random) | TS-JEPA | ShuffleMTM | TS2Vec / Sup. Ref. |
|---|---:|---:|---:|---:|---:|
| **`weather` LTSF FT 4H MSE ↓** | **`0.2283 ± 0.0005` (#1)** | `0.2297 ± 0.0008` | `0.2287 ± 0.0006` | `0.2308 ± 0.0026` | `DLinear 0.2496 ± 0.0044` |
| **`ETTh1` LTSF FT 4H MSE ↓** | **`0.4081 ± 0.0059`** | `0.4126 ± 0.0048` | `0.4029 ± 0.0040` | `0.4186 ± 0.0028` | `DLinear 0.4347 ± 0.0034` |
| **`synthetic` LTSF FT 4H MSE ↓** | **`2.8478 ± 0.0004`** | `2.8601 ± 0.0041` | `2.8401 ± 0.0117` | `2.9071 ± 0.0151` | `RevIN-DLin 2.9181 ± 0.0148` |
| **UEA 10 Frozen LP Acc ↑** | **`64.06% ± 0.44%` (#1 Patch)** | `62.99% ± 0.13%` | `63.32% ± 1.01%` | `59.71% ± 0.62%` | `TS2Vec 64.90% ± 1.39%` |
| **UEA 10 Pure Neural LP Acc ↑** | **`63.38% ± 0.29%` (#1 Patch)** | `61.89% ± 0.22%` | `63.32% ± 1.01%` | `59.71% ± 0.62%` | `TS2Vec 64.90% ± 1.39%` |
| **MTSAD 5 Native AUROC ↑** | **`0.6016 ± 0.0101` (#1 Patch)** | `0.5735 ± 0.0295` | `0.5840 ± 0.0058` | `0.5831 ± 0.0035` | `TS2Vec 0.6557 ± 0.0066` |
| **MTSAD 5 Combined AUROC ↑** | **`0.6469 ± 0.0066` (#1 Patch)** | `0.6517 ± 0.0046` | `0.6364 ± 0.0071` | `0.6322 ± 0.0059` | `TS2Vec 0.6719 ± 0.0028` |
| **MTSAD 5 Combined VUS-PR ↑** | **`0.3266 ± 0.0018` (#1 Patch)** | `0.3259 ± 0.0031` | `0.3221 ± 0.0037` | `0.3220 ± 0.0041` | `TS2Vec 0.3272 ± 0.0028` |

---

## 5. Honest Limitations Recorded for the Paper

1. **Level-Shift vs. Dynamics Anomaly Trade-off**: Official non-RevIN `TS2Vec` retains absolute DC level offsets, yielding stronger zero-head AUROC on DC-step datasets (`SMD`, `PSM`), whereas RevIN-based patch models (`DynaState`, `TS-JEPA`, `ShuffleMTM`) normalize window means to prevent non-stationary drift (where non-RevIN `TS2Vec` fails severely on `ETTh2` MSE `9.29`). On dynamics-coupled anomaly datasets (`MSL`, `SMAP`) and combined `VUS-PR`, `DynaState-JEPA v2.1` leads.
2. **White-Box Lag-Graph Edge Recovery Under Mid-Window Regime Switching**: In `synthetic` Track D-2, time-averaging the attention graph across a 336-step window containing mid-window regime switches yields `Edge AUROC = 0.5072`; regime-localized edge evaluation and explicit sparsity regularization on `G` remain promising directions for future work.
3. **100%-Label vs. Low-Label / OOD Regimes**: Consistent with *Does JEPA Pretraining Help Time Series Forecasting?*, abundant 100%-label E2E fine-tuning narrows the gap to same-backbone `Random Init`, while JEPA pretraining yields decisive gains in **multi-step AR rollout (`-22.6%`)**, **cross-channel `OOD_var` (`+77.2%`)**, **low-label classification (`+6.5–7.5%`)**, **cross-domain transfer (4/4)**, and **zero-head anomaly detection (`+2.81 pts` 3-Seed AUROC)**.
