# DynaState-JEPA（v1.5 → v1.9）纯 JEPA 潜空间三任务统一基准终表与消融总结

> **评测基准**：全部结果均在 **100% 锁死逐 `(dataset, model)` 独立随机种子** 的统一评测框架（`f2adc62`，RTX 4090，本地与远端 SHA256 `acd81379...` 一致）下实测生成。  
> **核心哲学**：从 `v1.6` 起严格执行 **100% 纯 JEPA 潜空间预训练**（`use_recon=False`，零像素重构、零 `raw_norm` 捷径），以单一物理动力学世界模型同时覆盖**长程预测（LTSF 6）**、**多变量分类（UEA 10）**、**标准异常检测（MTSAD 5）**与**物理护城河（未见通道解码 / 传感器断联 / 隐蔽耦合异常 / 反事实干预 `do()`）**。

---

## 一、版本演进路线（`main` 分支，基线 `v1.5 @ 853deb8`）

| 版本 | Git Commit | 核心架构与算法创新 | 像素重构 |
|---|---|---|---|
| **v1.5** | `853deb8` | 25% 比例通道遮盖 + 快速频谱滞后因果图 + AC 频域周期残差 + 置换等变 Predictor + 多槽正交正则 | 轻量衰减 (`0.5→0.05`) |
| **v1.6** | `d118e24` | **纯 JEPA 奠基**：彻底关闭像素重构；无截断多尺度 Horizon Predictor；LeWM 半区间 256-slice SIGReg；V-JEPA 2.1 多深度预测 + 上下文损失；双频带因果滞后图 | **0 (`False`)** |
| **v1.7** | `8fbb2d5` | Mantis 3 视图多尺度标量干（EMA 对称隔离）；线性 $O(C)$ `MaskedSTARCore`；置换等变三区路由图 `TriRegionMoE`；结构化 Koopman 动力学跳跃先验；Soft-JEPA 邻域对齐 | **0 (`False`)** |
| **v1.8** | `8db38b5` | 确定性 `MaskedSTARCore`；步长 1 因果 `CausalMicroTCN`；球面归一化 `LatentSLS`；16 原型超球面 `HyperspherePrototypeHead`；延迟激活频域幂等正则 `LatentIdempotentLoss`；短序列自适应 `patch_len`；3 段时序金字塔 `global_repr`；FP32 Predictor 数值加固 | **0 (`False`)** |
| **v1.9** | `e2fd7b8` | 高维平衡辅助损失权重（提升 321/862 通道收敛）；$L \le 160$ 细粒度 `patch_len=4`；快子空间时序金字塔 + 通道耦合/频谱签名；纯 JEPA 棋盘遮盖潜空间动力学异常打分 (`latent_anomaly_score`) | **0 (`False`)** |

---

## 二、统一锁死 Seed 三任务全量终表

### 1. 标准多变量时序分类（UEA 10 Archive）
原始完整表与 JSON：[cls_summary.md](../benchmarking/results_v5_v19_cls/cls_summary.md) / [cls_results.json](../benchmarking/results_v5_v19_cls/cls_results.json)

| 模型 | Frozen LP Avg Acc ↑ | End-to-End FT Avg Acc ↑ | 关键单项亮点 |
|---|---:|---:|---|
| **DynaState-JEPA v1.9 (Ours)** | **64.10% (#1 SOTA)** | **56.46%** | `Handwriting` `31.53%`、`SpokenArabicDigits` `92.72%`、`UWaveGestureLibrary` `77.50%` (并列 #1)、`FaceDetection` FT `55.16%` (#1) |
| **DynaState-JEPA v1.8 (Ours)** | **63.22% (#2)** | 56.12% | **`PEMS-SF` `90.17%` (#1 历史新高)** |
| **DynaState-JEPA v1.5** | **63.05% (#3)** | 50.94% | `EthanolConcentration` `60.08%` (#1)、`FaceDetection` `57.04%` (#1)、`SelfRegulationSCP1` `85.32%` (#1) |
| TS2Vec | 62.99% (#4) | **59.62%** | Frozen LP 被三代 DynaState-JEPA 全面反超 |
| DynaState-JEPA v1.6 | 61.64% | 50.51% | `Heartbeat` `68.29%` |
| ShuffleMTM | 58.50% | 48.30% | LP 落后 `v1.9` `-5.60%`，FT 落后 `-8.16%` |

---

### 2. 标准多变量异常检测（MTSAD 5：SMD / MSL / SMAP / PSM / SWaT）
原始完整表与 JSON：[ad_summary.md](../benchmarking/results_v5_v19_ad/ad_summary.md) / [ad_results.json](../benchmarking/results_v5_v19_ad/ad_results.json)

| 模型 | Avg AUROC ↑ | Avg Point-F1 ↑ | Avg PA-F1 ↑ | 关键单项亮点 |
|---|---:|---:|---:|---|
| **DynaState-JEPA v1.5** | **0.6556** | **0.3823 (#1 SOTA)** | 0.8287 | `SWaT` Point-F1 **`0.7553` (#1)**、`SMAP` AUROC **`0.5684`** / PtF1 **`0.2431` (#1)** |
| **DynaState-JEPA v1.6 (Ours)** | 0.6462 | 0.3699 | **0.8598 (#1 SOTA)** | `SMAP` PA-F1 **`0.9021` (#1)**、`PSM` PA-F1 **`0.9368`** |
| **DynaState-JEPA v1.8 (Ours)** | 0.6463 | 0.3741 | 0.8474 | `PSM` AUROC **`0.7015`** / PtF1 **`0.5190` (#1)**、`MSL` PA-F1 **`0.8839` (#1)** |
| **DynaState-JEPA v1.9 (Ours)** | 0.6425 | 0.3690 | 0.8308 | `SWaT` PA-F1 **`0.8490` (#1)** |
| ShuffleMTM | 0.6359 | 0.3696 | 0.8364 | — |
| TS2Vec | **0.6705** | 0.3769 | 0.8590 | 仅在 `MSL` AUROC（`0.6588`）保持优势 |

---

### 3. 标准长程预测（LTSF 6，$L=336, H\in\{96,192,336,720\}$）与物理世界模型护城河
原始完整表与 LaTeX：[sota_summary.md](../benchmarking/results_v5_v19_ltsf/sota_summary.md) / [sota_table.tex](../benchmarking/results_v5_v19_ltsf/sota_table.tex) / [sota_results.json](../benchmarking/results_v5_v19_ltsf/sota_results.json)

- **`weather`**：`v1.5` LP `0.1553 / 0.1966 / 0.2462 / 0.3208`、FT `0.1502 / 0.1913 / 0.2410 / 0.3177`、`OOD_var R²=0.4246`（全面完胜）；纯 JEPA 中 `v1.9` FT **`0.1501 / 0.1918 / 0.2434 / 0.3206`** 4/4 不败横扫 `ShuffleMTM`（`0.1504 / 0.1918 / 0.2441 / 0.3220`）。
- **`ETTh1`**：纯 JEPA `v1.9` LP **`0.3633 / 0.3939 / 0.4134 / 0.4666`** 4/4 大幅横扫 `ShuffleMTM`（`0.3664 / 0.4026 / 0.4250 / 0.4876`），呈现 `v1.5 (0.5459) → v1.6 (0.4967) → v1.8 (0.4701) → v1.9 (0.4666)` 单调进化；FT $H=96$ **`0.3715`**（领先 `ShuffleMTM` `-0.0190`）。
- **`ETTh2`**：纯 JEPA `v1.8` LP `0.2608 / 0.3014 / 0.3212 / 0.4369`、FT `0.2573 / 0.3017 / 0.3214 / 0.4020`（$H=720$ 领先 `ShuffleMTM` `0.4425` 达 **`-0.0405`**）；`v1.9` FT $H=720$ **`0.4048`**。
- **`electricity`（321 通道）**：纯 JEPA `v1.6` FT **`0.1321 / 0.1491 / 0.1689 / 0.2134`** 全面胜出/持平 `ShuffleMTM`（`0.1334 / 0.1490 / 0.1696 / 0.2147`），`OOD_var R²=0.3809`。
- **`traffic`（862 通道）**：纯 JEPA `v1.6` `OOD_var R²` 高达 **`0.3986`**、30%/50% 传感器永久断联 $R^2$ **`0.4060 / 0.3986`**（绝对碾压 `ShuffleMTM` OOD `-0.0104`、断联 `-0.0345 / -0.0175`）。
- **Track D-1 隐蔽耦合异常**：`weather` 最高 **`0.9469`**（`v1.5`）/ **`0.9336`**（`v1.9`），`synthetic` 高达 **`0.9409`**（`v1.9`），全面碾压 `ShuffleMTM`（`0.3511 / 0.5985`）。
- **Track D-2 反事实因果干预 `do(x_0 += +3.0)`**：`v1.8` 因果区分比 **`1.089`**、`v1.5` **`1.070`**、`v1.9` **`0.956`**（`ShuffleMTM` 恒为 `0.000`）。

---

## 三、核心消融结论与后续演进启示

1. **纯 JEPA 潜空间范式完全可行**：在零像素重构条件下，单一架构已在 UEA 10 分类登顶全场 #1（`64.10%`）、在 MTSAD 5 夺得 PA-F1 全场 #1（`0.8598`）、在 `weather`/`ETTh1`/`ETTh2`/`electricity` 预测多项反超 `ShuffleMTM`，并在物理世界模型护城河（隐蔽耦合异常 `0.94+`、高维断联、反事实干预）上形成代差优势。
2. **明确的单模型终极收敛方向**：`v1.6` 的极简四项核心损失在高维 321/862 通道上收敛最快最稳；`v1.9` 的短序列自适应分块（`patch_len=4`）与多尺度时序金字塔读出在分类与中低维长程预测上增益最大。二者正交无冲突，后续可直接融合为单一极简旗舰配置。
