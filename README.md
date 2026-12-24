# DynaState-JEPA v2.1

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/pytest-121%20passed-brightgreen.svg)](tests/)
[![Protocol](https://img.shields.io/badge/Benchmark-Protocol%20v8-0B559F.svg)](benchmarking/results_v8_protocol_report.md)

**DynaState-JEPA** is a **100% pure Joint-Embedding Predictive Architecture (JEPA)** for multivariate time series (`use_recon=False`, zero pixel-level reconstruction) that models multivariate observations as coupled sensor projections of an underlying physical dynamical system.

By combining a channel-independent time-frequency encoder, a permutation-equivariant sparse causal lag-graph, decoupled dual-stream gating, Cayley-orthogonal slow/fast subspace decomposition with multi-slot macro-state pooling, a wide-band structured Koopman $\Delta t$-AdaLN latent predictor, and calibrated SIGReg anti-collapse regularization, **a single pretrained DynaState-JEPA v2.1 backbone** achieves strong performance simultaneously across **long-term forecasting (LTSF)**, **multivariate classification (UEA-10)**, **native zero-downstream-head anomaly detection (MTSAD-5)**, **multi-step autoregressive rollout stability**, **unseen-channel virtual sensing**, and **low-label / cross-channel-count transfer**.

<p align="center">
  <img src="Ideas/dynastate_jepa_v2_1_fig1_overview.png" width="96%" alt="DynaState-JEPA v2.1 Architecture Overview"/>
</p>

---

## Key Highlights (Benchmark Protocol v8)

All models in Protocol v8 are evaluated under equalized parameter budgets (`1.63M–2.05M`), unified adaptive patching, identical channel subsampling (`max_train_channels=64`), chronological validation early stopping, converged downstream fine-tuning (`4 freeze + 15 FT`), four supervised reference anchors (`Vanilla DLinear` AAAI'23, `RevIN-DLinear`, `PatchTST` ICLR'23, `iTransformer` ICLR'24), modern SSL baselines including `TS-JEPA`, `ShuffleMTM`, and `TimeSiam` (ICML'24), and `2×2` same-backbone Random Init diagnostics.

<p align="center">
  <img src="paper_assets/figures/fig1_pareto_4d_radar.png" width="96%" alt="Unified 4-D Pareto Frontier"/>
</p>

### 1. Long-Term Multivariate Forecasting (5 Real-World Benchmarks, $L=336$, 20 Cells Avg FT MSE ↓)

| Model | Weather ($C{=}21$) | ETTh1 ($C{=}7$) | ETTh2 ($C{=}7$) | ECL ($C{=}321$) | Traffic ($C{=}862$) | **5-DS Avg MSE ↓** | **5-DS `OOD_var` $R^2$ ↑** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **DynaState-JEPA v2.1 (Ours)** | 0.2284 | 0.4078 | 0.3356 | **0.1552** | 0.4012 | **0.3056 (#1 SSL+Sup)** | **+0.2368** *(+77.2% vs Rand)* |
| **DynaState-JEPA v2.0** | 0.2297 | 0.4042 | 0.3565 | 0.1563 | **0.4005** | 0.3094 | **+0.2719 (#1)** |
| *RevIN-DLinear (Sup. Ref.)* | 0.2483 | 0.4075 | 0.3148 | 0.1624 | 0.4230 | 0.3112 | — |
| TS-JEPA *(2.05M)* | 0.2294 | 0.3997 | 0.3381 | 0.1598 | 0.4355 | 0.3125 | +0.1255 *(-36.7% vs Rand)* |
| ShuffleMTM *(1.63M)* | 0.2336 | 0.4195 | 0.3311 | 0.1664 | 0.4210 | 0.3143 | +0.2475 *(`traffic -0.0079`)* |
| *iTransformer (ICLR'24, Sup.)* | 0.2360 | 0.4248 | 0.3480 | 0.1617 | 0.4198 | 0.3181 | — |
| *PatchTST (ICLR'23, Sup.)* | 0.2284 | 0.4500 | 0.3575 | 0.1579 | 0.4015 | 0.3191 | — |
| TimeSiam *(ICML'24, 1.63M)* | **0.2281** | 0.4360 | 0.3391 | 0.1668 | 0.4357 | 0.3211 | +0.2253 *(`traffic -0.2425`)* |
| *Vanilla DLinear (AAAI'23, Sup.)* | 0.2523 | 0.4312 | 0.3692 | 0.1598 | 0.4246 | 0.3274 | — |
| TF-C *(1.99M)* | 0.2374 | 0.4725 | 0.3811 | 0.1690 | 0.4272 | 0.3374 | -0.3221 |
| TS2Vec *(Official non-RevIN)* | 0.2838 | 1.1867 | 9.2881 | 0.3109 | 0.7508 | 2.3641 | -0.0556 |

- **`#1 OVERALL` across all 11 SSL and supervised models (`0.3056`)**: beats Vanilla `DLinear` (`-6.7%`) and `iTransformer (Sup.)` (`-3.9%`) on **5/5 real-world datasets**, beats/ties `PatchTST (Sup.)` (`-4.2%`) on **5/5 datasets**, and beats `RevIN-DLinear` on all 3 high-coupling datasets (`Weather -8.0%`, `ECL -4.5%`, `Traffic -5.2%`).
- Outperforms `TS-JEPA` (`-8.0%` on `Traffic`), `ShuffleMTM` (`-6.8%` on `ECL`, `-4.7%` on `Traffic`), and `TimeSiam` (`-4.8%` overall; `-7.9%` on `Traffic`, `+4.11%` on UEA-10, `+1.95 pts` on MTSAD-5 Native AD).

### 2. Multi-Seed Confirmation Across All Three Tasks (`seed ∈ {42, 43, 44}`, Mean ± Std)

| Benchmark & Protocol | **DynaState-JEPA v2.1 (Ours)** | DynaState v2.1 (Rand.) | TS-JEPA | ShuffleMTM | TS2Vec / Sup. Ref. |
|---|---:|---:|---:|---:|---:|
| **Weather LTSF FT 4H MSE ↓** | **0.2283 ± 0.0005 (#1)** | 0.2297 ± 0.0008 | 0.2287 ± 0.0006 | 0.2308 ± 0.0026 | DLinear 0.2496 ± 0.0044 |
| **ETTh1 LTSF FT 4H MSE ↓** | **0.4081 ± 0.0059** | 0.4126 ± 0.0048 | 0.4029 ± 0.0040 | 0.4186 ± 0.0028 | DLinear 0.4347 ± 0.0034 |
| **Synthetic LTSF FT 4H MSE ↓** | **2.8478 ± 0.0004** | 2.8601 ± 0.0041 | 2.8401 ± 0.0117 | 2.9071 ± 0.0151 | RevIN-DLin 2.9181 ± 0.0148 |
| **UEA-10 Frozen LP Acc ↑** | **64.06% ± 0.44% (#1 Patch)** | 62.99% ± 0.13% | 63.32% ± 1.01% | 59.71% ± 0.62% | TS2Vec 64.90% ± 1.39% |
| **UEA-10 Pure Neural LP Acc ↑** | **63.38% ± 0.29% (#1 Patch)** | 61.89% ± 0.22% | 63.32% ± 1.01% | 59.71% ± 0.62% | TS2Vec 64.90% ± 1.39% |
| **MTSAD-5 Native Zero-Head AUROC ↑** | **0.6016 ± 0.0101 (#1 Patch)** | 0.5735 ± 0.0295 | 0.5840 ± 0.0058 | 0.5831 ± 0.0035 | TS2Vec 0.6557 ± 0.0066 |
| **MTSAD-5 Combined VUS-PR ↑** | **0.3266 ± 0.0018 (#1 Patch)** | 0.3259 ± 0.0031 | 0.3221 ± 0.0037 | 0.3220 ± 0.0041 | TS2Vec 0.3272 ± 0.0028 |

### 3. Multi-Step Autoregressive Rollout & World-Model Moat

<p align="center">
  <img src="paper_assets/figures/fig2_rollout_stability.png" width="96%" alt="Multi-Step Autoregressive Rollout Stability"/>
</p>

- **16-Step AR Rollout Stability (`step=24`, 384h)**: **#1 at every horizon $K \in \{1, 2, 4, 8, 16\}$** on both `Weather` (`4.66`, `-64.5%` vs. `ShuffleMTM`, `-8.3%` vs. `TS-JEPA`) and `ETTh1` (`9.59`, `-43.0%` vs. `ShuffleMTM`, `-22.6%` vs. `Random Init`).
- **Anti-Collapse Physics (`2×2` Diagnostic)**: Dense CI `TS-JEPA` suffers dimensional collapse on white-box synthetic probing (`Eff. Rank: 14.22 → 7.54`, `s_slow R² = -0.0075`), whereas `DynaState-JEPA v2.1` expands effective rank by **`+56%`** (`27.52 → 42.96`) and achieves **`#1` `s_slow R² = +0.1938`**.
- **Low-Label & Cross-Channel-Count Transfer**: `#1` across all 4 label fractions (`5% / 10% / 20% / 100%`) on `SpokenArabicDigits` & `UWaveGestureLibrary`, and `4/4` positive LP transfer gains over Random Init including zero-architecture-change `ECL (C=321) → ETTh2 (C=7)`.

### 4. Mechanistic Interpretability & 6-Item Leave-One-Out Ablation

<p align="center">
  <img src="paper_assets/figures/fig5_mechanistic_interpretability.png" width="96%" alt="Mechanistic Interpretability: SVD Spectra, Learned Atmospheric Physics Graph, 4-Slot PMA"/>
</p>

- **Zero-Supervision Physical Discovery (Fig. 5)**: On 21-sensor `Weather`, the learned sparse causal lag-graph `G` spontaneously recovers real atmospheric physics subsystems (**Thermodynamics** `Temp ↔ Tpot ↔ VPmax`, **Wind** `MaxW ↔ Wind`, **Solar** `PAR ↔ SWDR`, **Moisture** `Tdew ↔ VPact ↔ SpecH`), while the 4 PMA slots specialize into **Air-Mass** (`RH + AirDen`) vs. **Advection/Precipitation** (`Wind + Rain`) modes.
- **Protocol v8 6-Item Ablation ([Table 6](paper_assets/tables/table6_v21_ablation.tex))**: Removing `SIGReg` collapses Effective Rank by **`-54%`** (`42.96 → 19.94`); removing `Causal Lag Graph` crashes Native Zero-Head AD by **`-3.14 pts`** (`0.5418 → 0.5104`); collapsing PMA to `1` slot destroys `s_slow` recovery (`+0.1938 → -0.0676`) and drops Native AD (`-2.19 pts`); removing `Koopman & Disp. Prior` hurts 4/5 core tracks (`UEA -1.86%`, `s_slow -28%`, Weather/ETTh1 FT).

See the full report in [benchmarking/results_v8_protocol_report.md](benchmarking/results_v8_protocol_report.md).

---

## Installation

```bash
git clone https://github.com/t12131219/DynaState-JEPA.git
cd DynaState-JEPA

# Recommended: Python 3.10+ with PyTorch 2.4+ (CUDA 12.x)
pip install -e ".[dev]"

# Verify installation (121 unit & integration tests)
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

## Quickstart (`DynaState-JEPA v2.1`)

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
    v21_mode=True,  # Enables v2.1 flagship (set v20_mode=True for v2.0 baseline)
).cuda()

x = torch.randn(16, 336, 21, device="cuda")  # [Batch, Length, Channels]

# 1. Pure-JEPA Pretraining Step (zero pixel reconstruction)
losses, diagnostics = model.forward_pretrain(x, progress=0.5)
losses["loss"].backward()
model.update_ema(momentum=0.996)

# 2. Downstream Representations (Forecasting / Classification / Virtual Sensing)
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

# 5. Supervised SOTA Reference Anchors (PatchTST & iTransformer) & 6-Item v2.1 Ablation
python -u benchmarking/run_supervised_sota.py --output-dir benchmarking/results_v8_sup_sota --resume
python -u benchmarking/run_v21_ablation.py --output-dir benchmarking/results_v8_ablation --resume

# 6. Regenerate All Camera-Ready LaTeX Tables (Tables 1-6) & 300-DPI Figures (Figs 1-5)
python benchmarking/extract_interpretability.py --from-cache benchmarking/results_v8_interpretability/interp_data.json
python benchmarking/generate_paper_assets.py
python scripts/draw_v21_architecture_diagrams.py
```

---

## Repository Structure

```text
.
├── src/dynastate_jepa/              # Core model library (v1.2 -> v2.0 -> v2.1 flagship)
│   ├── models/                      # Encoder, SparseLagGraphAttention, StructuredKoopman, DynaStateJEPA
│   ├── losses/                      # SIGRegLoss (calibrated Epps-Pulley), MaskGenerator, objectives
│   ├── data/                        # Chronological CSV datasets & SyntheticLagRegimeDataset
│   └── eval/                        # Diagnostics (effective rank, OOD probe) & DLinear / RevIN-DLinear
├── benchmarking/                    # Protocol v8 unified benchmark suite
│   ├── adapters/                    # DynaState (v1.3..v2.1 + Rand.), TS-JEPA (+ Rand.), ShuffleMTM, TimeSiam, TS2Vec, TF-C
│   ├── configs/                     # sota_v8.yaml, classification_v8.yaml, anomaly_v8.yaml
│   ├── run_{sota,classification,anomaly}_benchmark.py
│   ├── run_supervised_sota.py       # Protocol v8 PatchTST (Sup.) & iTransformer (Sup.) reference anchors
│   ├── run_v21_ablation.py          # Protocol v8 6-item leave-one-out ablation runner (Table 6)
│   ├── extract_interpretability.py  # Zero-retrain SVD, causal lag-graph, and PMA slot extractor (Fig. 5)
│   ├── run_ssl_highlights.py        # Low-label, cross-domain/cross-channel transfer, AR rollout, 4-D Pareto
│   ├── world_model_moat.py          # Track C blackout & Track D relational anomaly / graph recovery
│   ├── generate_paper_assets.py     # Reproducible LaTeX table + figure generator
│   ├── results_v8_{ltsf,cls,ad,sup_sota,ablation,interpretability,highlights,multiseed}/
│   └── results_v8_protocol_report.md
├── paper_assets/
│   ├── tables/                      # table1_ltsf_main.tex .. table6_v21_ablation.tex
│   └── figures/                     # fig1_pareto_4d_radar .. fig5_mechanistic_interpretability (.png & .pdf)
├── Ideas/                           # Architecture overview & module logic diagrams (.png/.pdf/.svg)
├── scripts/                         # Training, evaluation, and architecture diagram scripts
└── tests/                           # 121 unit & integration tests (seeding, gradients, Protocol v8, B1/B3)
```
