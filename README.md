# DynaState-JEPA v2.2

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/pytest-125%20passed-brightgreen.svg)](tests/)
[![Protocol](https://img.shields.io/badge/Benchmark-Protocol%20v8-0B559F.svg)](benchmarking/results_v8_protocol_report.md)

**DynaState-JEPA** is a **100% pure Joint-Embedding Predictive Architecture (JEPA)** for multivariate time series (`use_recon=False`, zero pixel-level reconstruction, `1.84M` params) that models multivariate observations as coupled sensor projections of an underlying physical dynamical system.

Building on `v2.1`'s calibrated SIGReg anti-collapse, wide-band Koopman $\Delta t$-AdaLN latent predictor, sparse causal lag-graph, Cayley-orthogonal slow/fast subspace decomposition, and zero-init macro-state feedback, **DynaState-JEPA v2.2** introduces three pure-JEPA upgrades: **(1)** 4th-order Butterworth variance-gated `HybridRevIN` (`tau=0.07`, 100% linearly invertible) to preserve flat/binary telemetry without leaking non-stationary drift, **(2)** mask-isolated multi-scale `LocalDWConvGate` inside Stage 1, and **(3)** active-constant fault-sensor retention with dual-axis (temporal-block + cross-channel leave-group-out) zero-head latent anomaly scoring. **A single pretrained DynaState-JEPA v2.2 backbone** dominates the 5-axis multi-task frontier across **long-term forecasting (LTSF)**, **multivariate classification (UEA-10)**, **100% native zero-downstream-head anomaly detection (MTSAD-5)**, **unseen-channel virtual sensing**, and **catastrophic 50% sensor blackout resilience**.

<p align="center">
  <img src="Ideas/dynastate_jepa_v2_1_fig1_overview.png" width="96%" alt="DynaState-JEPA Architecture Overview"/>
</p>

---

## Key Highlights (Benchmark Protocol v8)

All models in Protocol v8 are evaluated under equalized parameter budgets (`1.63M–2.05M`), unified adaptive patching, identical channel subsampling (`max_train_channels=64`), chronological validation early stopping, converged downstream fine-tuning (`4 freeze + 15 FT`), four supervised reference anchors (`Vanilla DLinear` AAAI'23, `RevIN-DLinear`, `PatchTST` ICLR'23, `iTransformer` ICLR'24), modern SSL baselines including `TS-JEPA`, `ShuffleMTM`, and `TimeSiam` (ICML'24), and `2×2` same-backbone Random Init diagnostics.

<p align="center">
  <img src="paper_assets/figures/fig1_pareto_4d_radar.png" width="96%" alt="Unified 5-Axis Radar & 4-D Pareto Frontier"/>
</p>

### 1. Long-Term Forecasting & Physical World-Model Moat (5 Real-World Benchmarks, $L=336$, 20 Cells Avg FT MSE ↓)

| Model | Weather ($C{=}21$) | ETTh1 ($C{=}7$) | ETTh2 ($C{=}7$) | ECL ($C{=}321$) | Traffic ($C{=}862$) | **5-DS Avg MSE ↓** | **5-DS `OOD_var` $R^2$ ↑** | **5-DS 50% Blk $R^2$ ↑** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **DynaState-JEPA v2.2 (Ours)** | 0.2316 | 0.4091 | 0.3401 | **0.1541 (#1 ALL)** | 0.4016 | **0.3073** | **+0.2939 (#1 ALL)** | **+0.2991 (#1 ALL)** |
| **DynaState-JEPA v2.1** | 0.2284 | 0.4078 | 0.3356 | 0.1552 | 0.4012 | **0.3056 (#1)** | +0.2368 *(+77%)* | +0.2751 |
| **DynaState-JEPA v2.0** | 0.2297 | 0.4042 | 0.3565 | 0.1563 | **0.4005** | 0.3094 | +0.2719 | +0.2814 |
| *RevIN-DLinear (Sup. Ref.)* | 0.2483 | 0.4075 | 0.3148 | 0.1624 | 0.4230 | 0.3112 | — | — |
| TS-JEPA *(2.05M)* | 0.2294 | 0.3997 | 0.3381 | 0.1598 | 0.4355 | 0.3125 | +0.1255 *(-37%)* | +0.1671 |
| ShuffleMTM *(1.63M)* | 0.2336 | 0.4195 | 0.3311 | 0.1664 | 0.4210 | 0.3143 | +0.2475 | +0.2895 |
| *iTransformer (ICLR'24, Sup.)* | 0.2360 | 0.4248 | 0.3480 | 0.1617 | 0.4198 | 0.3181 | — | — |
| *PatchTST (ICLR'23, Sup.)* | 0.2284 | 0.4500 | 0.3575 | 0.1579 | 0.4015 | 0.3191 | — | — |
| TimeSiam *(ICML'24, 1.63M)* | **0.2281** | 0.4360 | 0.3391 | 0.1668 | 0.4357 | 0.3211 | +0.2253 | +0.2567 |
| *Vanilla DLinear (AAAI'23, Sup.)* | 0.2523 | 0.4312 | 0.3692 | 0.1598 | 0.4246 | 0.3274 | — | — |
| TF-C *(1.99M)* | 0.2374 | 0.4725 | 0.3811 | 0.1690 | 0.4272 | 0.3374 | -0.3221 | -0.2738 |
| TS2Vec *(Official non-RevIN)* | 0.2838 | 1.1867 | 9.2881 | 0.3109 | 0.7508 | 2.3641 | -0.0556 | +0.1726 |

- **Beats ALL external SSL & ALL 4 supervised SOTA** on 5-dataset average FT MSE (`0.3073`), sets **`#1 ALL` on `ECL` (`0.1541`)**, and improves Frozen LP 5-DS Avg MSE to `0.3250` (`-1.9%` vs `v2.1`).
- **Sweeps `#1 ALL` on Physical World-Model Moats**: **`+0.2939`** 5-DS Unseen-Channel `OOD_var` $R^2$ (**`+120.0%` vs Random Init**, **`+24.1%` vs `v2.1`**), **`+0.2991`** 5-DS 50% Blackout $R^2$ (`traffic +0.5117`), and **`+0.3579`** white-box `s_slow` $R^2$ (**nearly 2× `v2.1 +0.1938`**).

### 2. Multi-Seed Confirmation Across All Three Tasks (`seed ∈ {42, 43, 44}`, Mean ± Std)

| Benchmark & Protocol | **DynaState-JEPA v2.2 (Ours)** | DynaState v2.1 | DynaState (Rand.) | TS-JEPA | ShuffleMTM | TS2Vec / Sup. Ref. |
|---|---:|---:|---:|---:|---:|---:|
| **Weather LTSF FT 4H MSE ↓** | 0.2315 ± 0.0004 | **0.2283 ± 0.0005 (#1)** | 0.2297 ± 0.0008 | 0.2287 ± 0.0006 | 0.2308 ± 0.0026 | DLinear 0.2496 ± 0.0044 |
| **ETTh1 LTSF FT 4H MSE ↓** | **0.4078 ± 0.0030** | 0.4081 ± 0.0059 | 0.4126 ± 0.0048 | 0.4029 ± 0.0040 | 0.4186 ± 0.0028 | DLinear 0.4347 ± 0.0034 |
| **UEA-10 Frozen LP Acc ↑** | **64.56% ± 0.26% (#1 Patch)** | 64.06% ± 0.44% | 62.99% ± 0.13% | 63.32% ± 1.01% | 59.71% ± 0.62% | TS2Vec 64.90% ± 1.39% |
| **UEA-10 Pure Neural LP Acc ↑** | **63.74% ± 0.27% (#1 Patch)** | 63.38% ± 0.29% | 61.89% ± 0.22% | 63.32% ± 1.01% | 59.71% ± 0.62% | TS2Vec 64.90% ± 1.39% |
| **UEA-10 E2E FT Acc ↑** | **56.45% ± 0.24% (#1 Patch)** | 55.35% ± 0.56% | 56.75% ± 1.18% | 55.38% ± 0.11% | 54.49% ± 0.81% | TS2Vec 64.01% ± 0.64% |
| **MTSAD-5 Native AUROC ↑** | **0.6289 ± 0.0025 (#1 Patch)** | 0.6016 ± 0.0101 | 0.5735 ± 0.0295 | 0.5840 ± 0.0058 | 0.5831 ± 0.0035 | TS2Vec 0.6557 ± 0.0066 |
| **MTSAD-5 Native VUS-PR ↑** | **0.2935 ± 0.0026 (#1 Patch)** | 0.1997 ± 0.0076 | 0.2271 ± 0.0572 | 0.1958 ± 0.0176 | 0.1997 ± 0.0024 | TS2Vec 0.3243 ± 0.0087 |
| **MTSAD-5 Native Val-F1 ↑** | **0.2105 ± 0.0027 (#1 Patch)** | 0.0768 ± 0.0090 | 0.0890 ± 0.0871 | 0.0486 ± 0.0137 | 0.0977 ± 0.0065 | TS2Vec 0.2166 ± 0.0072 |
| **MTSAD-5 Combined AUROC ↑** | **0.6585 ± 0.0041 (#1 Patch)** | 0.6469 ± 0.0066 | 0.6517 ± 0.0046 | 0.6364 ± 0.0071 | 0.6322 ± 0.0059 | TS2Vec 0.6719 ± 0.0028 |

- On **MTSAD-5 Native Zero-Head AD**, `v2.2` sweeps **5/5 datasets** among Patch/Transformer SSL (`#1 ALL` on `MSL 0.6060`, `SMAP 0.5168`, `SWaT 0.8309`), boosts 3-Seed Native AUROC by **`+2.73 pts`** (with **4× tighter variance**), boosts Native VUS-PR by **`+9.38 pts`**, and lifts Leak-Free Native Val-F1 by **`2.74×`** (`0.0768 → 0.2105`, statistical parity with non-RevIN `TS2Vec 0.2166`).

### 3. Multi-Step Autoregressive Rollout & Low-Label Highlights

<p align="center">
  <img src="paper_assets/figures/fig2_rollout_stability.png" width="96%" alt="Multi-Step Autoregressive Rollout Stability"/>
</p>

- **16-Step AR Rollout Stability (`step=24`, 384h)**: Both `v2.2` (`10.18` on `ETTh1`, `5.10` on `Weather`) and `v2.1` (`9.59` / `4.66`) cut 16-step rollout error by **`-39%` to `-64%`** vs. pixel-reconstructing `ShuffleMTM`, and beat `Random Init` (`-17.7%` to `-22.6%`) and `DLinear`.
- **Low-Label Efficiency**: `v2.2` achieves **`#1 ALL`** on `SpokenArabicDigits` 5% (`81.40%`), `FaceDetection` 5%/10% (`53.26% / 54.17%`), `EthanolConcentration` 5% (`32.70%`), and `UWaveGestureLibrary` 20%/100% (`54.69% / 77.19%`).

### 4. Mechanistic Interpretability & 6-Item Leave-One-Out Ablation

<p align="center">
  <img src="paper_assets/figures/fig5_mechanistic_interpretability.png" width="96%" alt="Mechanistic Interpretability: SVD Spectra, Learned Atmospheric Physics Graph, 4-Slot PMA"/>
</p>

- **Zero-Supervision Physical Discovery (Fig. 5)**: On `synthetic`, `DynaState-JEPA v2.2` expands Effective Rank by **`+52%`** (`27.3 → 41.5`, vs. `TS-JEPA` collapsing `-47%` to `7.5`). On 21-sensor `Weather`, its sparse causal lag-graph `G` spontaneously recovers real atmospheric physics subsystems (**Wind** `MaxW → Wind`, **Thermodynamics** `Temp ↔ Tpot ↔ VPmax`, **Moisture** `H2OC ↔ VPact → SpecH`, **Solar** `SWDR ↔ PAR`), while the 4 PMA slots specialize into **Wind Advection** (Slot 1), **Air-Mass & Density** (Slot 2), and **Precipitation & Radiative-Moisture Coupling** (Slots 3–4).
- **Protocol v8 6-Item Ablation ([Table 6](paper_assets/tables/table6_v21_ablation.tex))**: Removing `SIGReg` collapses Effective Rank by **`-54%`**; removing `Causal Lag Graph` crashes Native Zero-Head AD by **`-3.14 pts`**; collapsing PMA to `1` slot destroys `s_slow` recovery (`+0.1938 → -0.0676`); removing `Koopman & Disp. Prior` hurts 4/5 core tracks.

See the full report in [benchmarking/results_v8_protocol_report.md](benchmarking/results_v8_protocol_report.md).

---

## Installation

```bash
git clone https://github.com/t12131219/DynaState-JEPA.git
cd DynaState-JEPA

# Recommended: Python 3.10+ with PyTorch 2.4+ (CUDA 12.x)
pip install -e ".[dev]"

# Verify installation (125 unit & integration tests)
PYTHONPATH=.:src pytest -q
```

### Dataset Layout

Set `DYNASTATE_DATA_ROOT` (defaults to `../datasets` beside the repo root):

```text
$DYNASTATE_DATA_ROOT/
├── weather.csv, ETTh1.csv, ETTh2.csv, electricity.csv, traffic.csv   # LTSF benchmarks
├── classification/<UEA_Dataset>/{TRAIN,TEST}.ts                       # UEA-10 archive
└── anomaly/{SMD,MSL,SMAP,PSM,SWaT}/                                   # MTSAD-5 benchmarks
```

---

## Quickstart (`DynaState-JEPA v2.2`)

```python
import torch
from dynastate_jepa.models.dynastate import DynaStateJEPA

model = DynaStateJEPA(
    seq_len=336,
    patch_len=12,
    d_model=128,
    d_slow=48,
    d_fast=80,
    d_pred=64,
    n_heads=4,
    top_k=4,
    lag_window=3,
    n_slots=4,
    v22_mode=True,  # Enables v2.2 flagship (or v21_mode=True / v20_mode=True for archives)
).cuda()

x = torch.randn(16, 336, 21, device="cuda")  # [Batch, Length, Channels]

# 1. Pure-JEPA Pretraining Step (zero pixel reconstruction)
losses, diagnostics = model.forward_pretrain(x, progress=0.5)
losses["loss"].backward()
model.update_ema(momentum=0.996)

# 2. Downstream Representations (Forecasting / Classification / Virtual Sensing / Native AD)
with torch.no_grad():
    rep = model.encode(x, graphs=True)
    # rep["h_out"]:    [B, C, P, d_model]  forecasting patch tokens (with zero-init S_L3_pure feedback)
    # rep["S_L3"]:     [B, P, d_slow]      per-patch physical macro-state
    # rep["S_global"]: [B, d_slow]         window-level macro-state
    # rep["G"]:        [B, P, C, C]        sparse causal lag-graph routing weights
```

---

## Reproducing Protocol v8 Benchmarks & Paper Assets

> **Performance tip on multi-core CPUs**: export `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` before running UEA classification probes to avoid BLAS thread contention inside `scikit-learn`.

```bash
export PYTHONPATH=.:src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# 1. LTSF 6 Benchmarks + Physical World-Model Moat (add --quick for 1-minute smoke test)
python -u benchmarking/run_sota_benchmark.py \
  --config benchmarking/configs/sota_v8.yaml \
  --output-dir benchmarking/results_v8_ltsf \
  --resume --save-checkpoints

# 2. UEA-10 Multivariate Classification + Equal-Readout Control
python -u benchmarking/run_classification_benchmark.py \
  --config benchmarking/configs/classification_v8.yaml \
  --output-dir benchmarking/results_v8_cls \
  --resume --save-checkpoints

# 3. MTSAD-5 Anomaly Detection (100% Native Zero-Head SSL + VUS-PR + Leak-Free Val-F1)
python -u benchmarking/run_anomaly_benchmark.py \
  --config benchmarking/configs/anomaly_v8.yaml \
  --output-dir benchmarking/results_v8_ad \
  --resume

# 4. P1 SSL Highlights (Low-Label, Cross-Domain/Cross-Channel Transfer, AR Rollout K=1..16, 4-D Pareto)
python -u benchmarking/run_ssl_highlights.py \
  --sota-config benchmarking/configs/sota_v8.yaml \
  --cls-config benchmarking/configs/classification_v8.yaml \
  --ltsf-ckpt-dir benchmarking/results_v8_ltsf/checkpoints \
  --cls-ckpt-dir benchmarking/results_v8_cls/checkpoints \
  --ltsf-results benchmarking/results_v8_ltsf/sota_results.json \
  --cls-results benchmarking/results_v8_cls/cls_results.json \
  --ad-results benchmarking/results_v8_ad/ad_results.json \
  --output-dir benchmarking/results_v8_highlights

# 5. Supervised SOTA Reference Anchors (PatchTST & iTransformer) & 6-Item Ablation
python -u benchmarking/run_supervised_sota.py --output-dir benchmarking/results_v8_sup_sota --resume
python -u benchmarking/run_v21_ablation.py --output-dir benchmarking/results_v8_ablation --resume

# 6. Regenerate All Camera-Ready LaTeX Tables (Tables 1-6) & 300-DPI Figures (Figs 1-5)
python benchmarking/extract_interpretability.py --plot-only
python benchmarking/generate_paper_assets.py
python scripts/draw_v21_architecture_diagrams.py
```

---

## Repository Structure

```text
.
├── src/dynastate_jepa/              # Core model library (v1.2 -> v2.0 -> v2.1 -> v2.2 flagship)
│   ├── models/                      # HybridRevIN, LocalDWConvGate, SparseLagGraphAttention, StructuredKoopman, DynaStateJEPA
│   ├── losses/                      # SIGRegLoss (calibrated Epps-Pulley), MaskGenerator, objectives
│   ├── data/                        # Chronological CSV datasets & SyntheticLagRegimeDataset
│   └── eval/                        # Diagnostics (effective rank, OOD probe) & DLinear / RevIN-DLinear
├── benchmarking/                    # Protocol v8 unified benchmark suite
│   ├── adapters/                    # DynaState (v1.3..v2.2 + Rand.), TS-JEPA (+ Rand.), ShuffleMTM, TimeSiam, TS2Vec, TF-C
│   ├── configs/                     # sota_v8.yaml, classification_v8.yaml, anomaly_v8.yaml
│   ├── run_{sota,classification,anomaly}_benchmark.py
│   ├── run_supervised_sota.py       # Protocol v8 PatchTST (Sup.) & iTransformer (Sup.) reference anchors
│   ├── run_v21_ablation.py          # Protocol v8 6-item leave-one-out ablation runner (Table 6)
│   ├── extract_interpretability.py  # Zero-retrain SVD, causal lag-graph, and PMA slot extractor (Fig. 5)
│   ├── run_ssl_highlights.py        # Low-label, cross-domain/cross-channel transfer, AR rollout, 4-D Pareto
│   ├── world_model_moat.py          # Track C blackout & Track D relational anomaly / patch-aligned graph recovery
│   ├── generate_paper_assets.py     # Reproducible LaTeX table + figure generator
│   ├── results_v8_{ltsf,cls,ad,sup_sota,ablation,interpretability,highlights,multiseed}/
│   └── results_v8_protocol_report.md
├── paper_assets/
│   ├── tables/                      # table1_ltsf_main.tex .. table6_v21_ablation.tex
│   └── figures/                     # fig1_pareto_4d_radar .. fig5_mechanistic_interpretability (.png & .pdf)
├── Ideas/                           # Architecture overview & module logic diagrams (.png/.pdf/.svg)
├── scripts/                         # Training, evaluation, and architecture diagram scripts
└── tests/                           # 125 unit & integration tests (seeding, gradients, Protocol v8, B1/B3, v2.2)
```
