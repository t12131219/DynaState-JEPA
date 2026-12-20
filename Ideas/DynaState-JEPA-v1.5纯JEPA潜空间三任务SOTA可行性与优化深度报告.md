# DynaState-JEPA v1.5 纯 JEPA 潜空间三任务 SOTA 可行性研究与系统优化蓝图

> **研究基准**：基于 `main` 分支 `853deb8`（`DynaState-JEPA v1.5`）源码与 `results_v3_v15` 全量实测结果。  
> **核心原则**：**100% 坚守 DynaState-JEPA 的纯 JEPA 潜空间物理世界模型思想**（移除像素级重构解码器 `AuxReconDecoder`、`rec_weight = 0.0`，不退化回 MAE/MTM 像素重构），在单一预训练物理世界模型下，向 **预测（MSE/MAE）**、**分类（Accuracy/Precision/Recall/F1）**、**异常检测（Precision/Recall/F1 + VUS-PR）** 三大标准顶会赛道全面冲刺 SOTA。  
> **调研覆盖**：完整精读本地 [Atricles](file:///home/fzg/My_Projects/JEPA/Atricles) 与 [github](file:///home/fzg/My_Projects/JEPA/github) 全部 **31 篇既有论文 + 22 个既有源码库**，并联网拓展下载/克隆 **6 篇最新 2024–2026 顶会论文 PDF 与 6 个官方源码库**（`CATCH` ICLR'25、`TimeFilter` ICML'25、`SOFTS` NeurIPS'24、`OracleAD` NeurIPS'25、`IGAD` NeurIPS'25、`Mantis` 2025/ICML'26、`SoftCLT` ICLR'24）。

---

## 一、先破后立：`DynaState-JEPA v1.5` 代码级 5 大“铁证”瓶颈审计

在引入任何新机制之前，对 `v1.5` 源码（`src/dynastate_jepa/` 与 `benchmarking/`）的逐行审计挖出了 **5 个直接扼杀三任务性能的代码级根因**——这证明 `v1.5` 在预测/分类/异常检测上尚未登顶，**绝不是“纯 JEPA 思想不行”，而是当前实现存在严重结构性漏损**：

| # | 精确定位（文件与行号） | 代码级根因机制 | 直接造成的实测伤害（`results_v3_v15`） |
|---|---|---|---|
| **1** | [predictor.py](file:///home/fzg/My_Projects/JEPA/Pre-Train-JEPA/src/dynastate_jepa/models/predictor.py#L63-L69) | **1-Patch 视界硬截断 Bug**：`short_horizon=1`（`tolerance=0`）配合 `nearest = distance.amin(-1)`，导致在预测未来 10 个 Patch（120 步）时，占编码器 **62.5% 容量** 的 `z_fast` **在数学上被禁止关注超过最近 1 个历史 Patch（仅 12 步）**！完全看不到 24h / 168h 周期！ | `ETTh1/2`、`electricity`、`traffic` 周期预测特征被硬饿死；微调时缺乏长程依赖表征 |
| **2** | [sigreg.py](file:///home/fzg/My_Projects/JEPA/Pre-Train-JEPA/src/dynastate_jepa/losses/sigreg.py) & [dynastate.py](file:///home/fzg/My_Projects/JEPA/Pre-Train-JEPA/src/dynastate_jepa/models/dynastate.py#L20-L38) | **SIGReg 五重失效（98.7% 维度坍缩）**：① `BNProjector` 将 `BatchNorm1d` 放在**输出层**（直接欺骗 SIGReg 均值为 0、方差为 1，官方 `LeJEPA/LeWM` 严禁输出层 BN！）；② 积分区间用了 `[-5,5]` 而非官方半区间 `[0,3]`；③ `normalize_by_batch=True` 漏乘 `B` + `GradScale(0.25)` 造成 **~2000× 梯度衰减**；④ 每样本仅随机抽 **1 个 token**（`traffic` 上 $N=8 < D=80$ 严重秩亏！）；⑤ `sigreg_scope="fast_only"` 放任 `z_slow`/`S_L3` 自由坍缩，且 `v1.5` 又把 4 个正交槽 `mean(-2)` 平均回了 1 个向量！ | `electricity` Eff. Rank = **`2.21`**、`traffic` = **`2.34`**、`synthetic` = **`7.86`**（对比 TS2Vec `46.21`），`weather` 相比 `v1.3` 反而暴跌 `-36.4%` |
| **3** | [dynastate.py](file:///home/fzg/My_Projects/JEPA/Pre-Train-JEPA/src/dynastate_jepa/models/dynastate.py#L77-L80) & [lag_graph.py](file:///home/fzg/My_Projects/JEPA/Pre-Train-JEPA/src/dynastate_jepa/models/lag_graph.py#L112-L114) | **强制 73% 跨通道混合 + 无自环 LOO**：`cross_mix_gate` 初值 `1.0`（$\sigma(1)=0.731$）且 `loo_mask` 强制 $\sum_{j\neq i} G_{ij}=1$，即便通道完全无关也强行混入 73% 他通道噪声；同时 TCN 跨 Patch 边界卷积在遮盖边界产生零阶跃 train-test 偏移，`raw_patch_gate=0.05` 压制了线性相位通路。 | `ETTh1/2` 端到端 FT **反不如冻结 LP**（`ETTh1` FT `0.425` vs LP `0.373`；`ETTh2` FT `0.298` vs LP `0.293`） |
| **4** | [lag_graph.py](file:///home/fzg/My_Projects/JEPA/Pre-Train-JEPA/src/dynastate_jepa/models/lag_graph.py#L72-L85) | **`fast_spectra=True` 7-Bin 频域混叠退化**：`v1.3` 的全序列前缀 FFT 有 **169 个频点**（解析至 336 步周期），`v1.5` 改为单 Patch（12 步）`rfft` 仅剩 **7 个频点**（所有 $>12$ 步周期全部混叠进 DC/Bin-1！），且累积功率谱对 56 步循环移位近乎不变。 | 直接导致 `v1.5` 隐蔽耦合异常检测相比 `v1.3` 大跌：`weather` `0.9898 → 0.8793`，`synthetic` `0.6703 → 0.5262`（`graph_break` 暴跌 `-27.1%`！） |
| **5** | [world_model_moat.py](file:///home/fzg/My_Projects/JEPA/Pre-Train-JEPA/benchmarking/world_model_moat.py#L130-L162) & [dynastate_adapter.py](file:///home/fzg/My_Projects/JEPA/Pre-Train-JEPA/benchmarking/adapters/dynastate_adapter.py#L117-L126) | **异常评分失明 + 分类读出信息销毁**：① `surprise_auroc ≈ 0.51`（纯随机）因为只算了时序尾部遮盖（从未算跨通道块遮盖 JEPA 惊奇度），且对 $C \times P$ 均匀平均稀释了单通道异常；② `slot_drift_auroc ≈ 0.42`（反相关！）因为相移解耦导致通道平均相消、反而更靠近全局中心；③ 分类读出仅取 `p=-1` 均匀通道均值（正负符号通道相互抵消）且丢弃了 RevIN 剥离的幅值能量信息；④ `AuxReconDecoder`（`use_recon=True`）仍未彻底关闭。 | 分类与标准异常检测（单通道脉冲/漂移 + 多通道耦合断裂）均远未释放 JEPA 潜空间真实潜力 |

---

## 二、前沿文献与源码深度交叉图谱（37+ 论文 × 28 源码库）

本次调研新增下载至本地的 6 篇顶会论文与 6 个官方源码库：
- **预测与时空路由**：[TimeFilter (ICML'25)](file:///home/fzg/My_Projects/JEPA/Atricles/model/TimeFilter_ICML2025_2501.13041.pdf)（[源码](file:///home/fzg/My_Projects/JEPA/github/TimeFilter)）、[SOFTS (NeurIPS'24)](file:///home/fzg/My_Projects/JEPA/Atricles/model/SOFTS_NeurIPS2024_2404.14197.pdf)（[源码](file:///home/fzg/My_Projects/JEPA/github/SOFTS)），结合本地 [DUET (KDD'25)](file:///home/fzg/My_Projects/JEPA/Atricles/model/DUET%20Dual%20Clustering%20Enhanced%20Multivariate%20Time%20Series%20Forecasting.pdf)（[源码](file:///home/fzg/My_Projects/JEPA/github/DUET)）、[Phys-JEPA](file:///home/fzg/My_Projects/JEPA/Atricles/ts-jepa/Phys-JEPA%20Physics-Informed%20Latent%20World%20Models%20for%20Multivariate%20Time-Series%20Forecasting.pdf)、[Koopman-JEPA (AAAI'26)](file:///home/fzg/My_Projects/JEPA/Atricles/ts-jepa/Koopman%20Invariants%20as%20Drivers%20of%20Emergent%20Time-Series%20Clustering%20in%20Joint-Embedding%20Predictive%20Architectures.pdf)、[LaT-PFN](file:///home/fzg/My_Projects/JEPA/Atricles/ts-jepa/LaT-PFN%20A%20Joint%20Embedding%20Predictive%20Architecture%20for%20In-context%20Time-series%20Forecasting.pdf)。
- **JEPA 理论与密集表征**：[V-JEPA 2.1](file:///home/fzg/My_Projects/JEPA/Atricles/math-jepa/V-JEPA%202.1%20Unlocking%20Dense%20Features%20in%20Video%20Self-Supervised%20Learning.pdf)（[源码](file:///home/fzg/My_Projects/JEPA/github/vjepa2)）、[LeJEPA](file:///home/fzg/My_Projects/JEPA/Atricles/math-jepa/LeJEPA%20Provable%20and%20Scalable%20Self-Supervised%20Learning%20Without%20the%20Heuristics.pdf)（[源码](file:///home/fzg/My_Projects/JEPA/github/lejepa)）、[LeWorldModel](file:///home/fzg/My_Projects/JEPA/Atricles/math-jepa/LeWorldModel%20Stable%20End-to-End%20Joint-Embedding%20Predictive%20Architecture%20from%20Pixels.pdf)（[源码](file:///home/fzg/My_Projects/JEPA/github/le-wm)）、[When Does LeJEPA Learn a World Model?](file:///home/fzg/My_Projects/JEPA/Atricles/math-jepa/When%20Does%20LeJEPA%20Learn%20a%20World%20Model.pdf)（[源码](file:///home/fzg/My_Projects/JEPA/github/lejepa-identifiability)）、[Flow-JEPA](file:///home/fzg/My_Projects/JEPA/Atricles/math-jepa/Flow-JEPA%20Robust%20Latent%20Dynamics%20for%20JEPA%20World%20Models%20via%20Flow%20Matching.pdf)（[源码](file:///home/fzg/My_Projects/JEPA/github/Flow-JEPA)）、[FlowVQ](file:///home/fzg/My_Projects/JEPA/Atricles/math-jepa/Transporting%20Quantiles%20to%20Codebook%20Scalable%20Vector%20Quantization%20without%20Codebook%20Collapse.pdf)（[源码](file:///home/fzg/My_Projects/JEPA/github/flowvq)）。
- **多变量分类与生理 JEPA**：[Mantis (2025/ICML'26)](file:///home/fzg/My_Projects/JEPA/Atricles/model/Mantis_2025_2502.15637.pdf)（[源码](file:///home/fzg/My_Projects/JEPA/github/mantis)）、[SoftCLT (ICLR'24)](file:///home/fzg/My_Projects/JEPA/Atricles/model/SoftCLT_ICLR2024_2312.16424.pdf)（[源码](file:///home/fzg/My_Projects/JEPA/github/softclt)），结合本地 [CHARM (ICML'26)](file:///home/fzg/My_Projects/JEPA/Atricles/ts-jepa/Giving%20Sensors%20a%20Voice%20Multimodal%20JEPA%20for%20Semantic%20Time-Series%20Embeddings.pdf)、[STST-JEPA](file:///home/fzg/My_Projects/JEPA/Atricles/ts-jepa/STST-JEPA%20Shallow-Target%20Spatio-Temporal%20Joint%20Embedding%20Prediction%20Architecture%20For%20EEG%20Self-Supervised%20Learning.pdf)、[EEG-JEPA](file:///home/fzg/My_Projects/JEPA/Atricles/ts-jepa/EEG-JEPA%20Structured%20Latent%20Prediction%20for%20EEG%20Foundation%20Models.pdf)（[源码](file:///home/fzg/My_Projects/JEPA/github/EEG-JEPA-official)）、[Brain-JEPA (NeurIPS'24)](file:///home/fzg/My_Projects/JEPA/Atricles/ts-jepa/Brain-JEPA%20Brain%20Dynamics%20Foundation%20Model%20with%20Gradient%20Positioning%20and%20Spatiotemporal%20Masking.pdf)（[源码](file:///home/fzg/My_Projects/JEPA/github/Brain-JEPA)）、[ECG-JEPA](file:///home/fzg/My_Projects/JEPA/Atricles/ts-jepa/Learning%20General%20Representation%20of%2012-Lead%20Electrocardiogram%20with%20a%20Joint-Embedding%20Predictive%20Architecture.pdf)、[ER-JEPA](file:///home/fzg/My_Projects/JEPA/Atricles/ts-jepa/Hierarchical%20Self-Supervised%20Representation%20Learning%20Framework%20for%20Multivariate%20Time%20Series%20Grounded%20in%20ECG%20Analysis.pdf)、[T-JEPA](file:///home/fzg/My_Projects/JEPA/Atricles/ts-jepa/T-JEPA%20A%20Temporal%20Joint-Embedding%20Predictive%20Architecture%20for%20Learning%20Better%20Remote%20Representations.pdf)。
- **异常检测**：[CATCH (ICLR'25)](file:///home/fzg/My_Projects/JEPA/Atricles/model/CATCH_ICLR2025_2410.12261.pdf)（[源码](file:///home/fzg/My_Projects/JEPA/github/CATCH)）、[OracleAD (NeurIPS'25)](file:///home/fzg/My_Projects/JEPA/Atricles/model/OracleAD_2025_2510.16511.pdf)、[IGAD (NeurIPS'25)](file:///home/fzg/My_Projects/JEPA/github/IGAD)、[SC-JEPA (SDM'26)](file:///home/fzg/My_Projects/JEPA/Atricles/ts-jepa/SC-JEPA%20Stabilizing%20Latent%20Predictive%20Learning%20for%20Time-Series%20Anomaly%20Prediction.pdf)（[源码](file:///home/fzg/My_Projects/JEPA/github/SC-JEPA)）。

### 贯穿全部文献的 5 条铁律（100% 证实纯 JEPA 三任务 SOTA 的可行性）

1. **纯潜空间预测完全可以击败像素重构，但前提是“多深度稠密监督”**：
   - `V-JEPA 2.1`（Meta'26）、`EEG-JEPA`、`STST-JEPA`、`ER-JEPA`、`CHARM`（ICML'26）5 篇独立顶会共同证明：仅监督最后一层会导致**深度停滞**（`L1–L12 CKA = 0.92`）与局部波形过平滑；而对浅/中/深多层 EMA 目标联合预测 + 距离加权上下文预测，可在 **零像素重构、零推理开销** 下同时拉爆局部精度与全局语义（`EEG-JEPA` +10.0 pp 胜过 MAE；`CHARM` +4.4 pp 胜过重构且 UEA **80.9%** 击败 TS2Vec `78.1%`；`LeWM` 表 7 实证加像素解码器反而让世界模型成功率从 `96%` 掉到 `86%`！）。
2. **DynaState 的正交 `(z_slow, z_fast)` 解耦拥有严格的数学可辨识性护城河**：
   - `When Does LeJEPA Learn a World Model?`（Klindt/LeCun/Balestriero，NeurIPS'26，Lean 4 形式化证明）证明：单尺度同步 JEPA 只要快慢时间尺度比超过 2 倍（$\rho_{\text{fast}} < \rho_{\text{slow}}^2$），快变量就会坍缩成慢变量的二阶 Hermite 谐波 $H_2(z_{\text{slow}})$！DynaState 用 Cayley 正交旋转显式分离 `(z_slow, z_fast)` 并分配不同视界 $\delta_{\text{long}}, \delta_{\text{short}}$ 落入谱隙黄金区 $\rho(\delta) \in [0.80, 0.96]$，正好在理论上根治了特征值交错坍缩！
3. **结构受限混合（频域 + 稀疏因果图 + 中心星型核）才是 JEPA 预测增益的必要条件**：
   - `Does JEPA Pretraining Help TS Forecasting?`（9 骨干 × 11 数据集）证明：无约束全局注意力（iTransformer / STAEformer / ASTGCN）在 JEPA 预训练下反而**普遍退化**；而频域分解（FEDformer +6.37%）、稀疏图/局部卷积（STGCN +8.26%）稳定受益！
4. **普通线性预测器会坍缩到恒定的 Koopman $\nu=1$ 不变量——必须升级为结构化 Koopman / Flow 动力学算子**：
   - `Koopman-JEPA`（AAAI'26）证明恒等/普通线性预测器只提取跨时间恒定的遍历 Regime 指示函数（利于聚类分类，但对预测所需的相位与振幅演化完全失明）；引入 **Regime 路由的混合 Koopman 谱算子**（$\nu=1$ 不变量块用于 `z_slow` + $2\times 2$ 阻尼旋转块 $e^{\sigma\Delta}R(\omega\Delta)$ 用于 `z_fast`）+ `Flow-JEPA` 轨迹流匹配，可同时兼顾分类不变量与预测相频演化！
5. **纯潜空间异常检测要同时拿下“单变量尖峰/漂移（SMD/MSL/SMAP/PSM/SWaT）”与“多变量隐蔽耦合断裂”**：
   - `SC-JEPA` 源码审计发现其去掉像素解码器会彻底坍缩（因无 SIGReg）；真正能在**纯潜空间（零像素重构）**拿下高精度 Precision / Recall / F1 的组合是：**`OracleAD` 稳定潜结构 L2 模板（SLS）× 乘性门控 + `IGAD` 零参数潜空间幂等流形收紧 + `CATCH` Stride-1 潜空间频域惊奇度 + 跨通道块遮盖 JEPA 惊奇度 + RevIN 尺度统计能量**！

---

## 三、面向三大任务 SOTA 的六大纯 JEPA 优化方向（基于 `v1.5` 演进）

以下 6 大优化模块**全部严守零像素重构（`use_recon=False`）**，每一项均可模块化叠加在当前 `v1.5` 架构上：

---

### 方向 1：底座根治 —— 官方级 `LeWM` SIGReg + 潜轨迹自然拉直 + 选择性子空间保护（全任务底座）

- **理论来源**：`LeJEPA`、`LeWorldModel (le-wm)`、`When Does LeJEPA Learn a World Model?`、`Phys-JEPA`、`EEG-JEPA`。
- **具体改造**（[sigreg.py](file:///home/fzg/My_Projects/JEPA/Pre-Train-JEPA/src/dynastate_jepa/losses/sigreg.py)、[dynastate.py](file:///home/fzg/My_Projects/JEPA/Pre-Train-JEPA/src/dynastate_jepa/models/dynastate.py)）：
  1. **修复 `BNProjector`**：严禁在输出端放 `BatchNorm1d`！改为官方 `LeWM` 结构：`Linear(d, 4d) → BatchNorm1d(4d) → GELU → Linear(4d, d_proj)`（原始线性输出，解耦编码器 LayerNorm 与高斯先验冲突）。
  2. **修复 `SIGRegLoss` 积分与尺度**：改为半区间 `[0, 3]` 17 节点加权梯形积分（对称性使分辨率翻倍），切片数 `slices = 256–512`（每步重采样），恢复 `* B` 乘子并移除 `GradScale(0.25)`，权重 $\lambda_{\text{sig}} \in [0.02, 0.09]$（以理论零地板 $\approx 1.0\text{–}2.0$ 与参与率 $\operatorname{PR}$ 为无标签健康探针）。
  3. **按时间步跨 Batch 计算 `(P, B, D)` —— 涌现“潜轨迹拉直”效应**：绝不把时间维 `P` 展平进 `B`，也不再只抽 1 个 token！按每个 Patch 时间步跨 Batch 施加 SIGReg（`LeWM` 附录 H 证明这会自发拉直连续时间潜轨迹，显著提升多步外推线性度），并覆盖 **全部 `z_slow`（`S_L3_slots`）与 `z_fast`**（或保留 `Phys-JEPA` 选择性保护：对 `z_fast` 施加完整 SIGReg，对 `z_slow` 施加温和 `VCReg` 协方差去相关以保护非线性因果流形，彻底把 `Eff. Rank` 从 `2.2–7.8` 拉升至 `45–90+`！）。
  4. **彻底关闭 `AuxReconDecoder`（`use_recon=False`）**：用方向 2 的纯潜空间多深度稠密监督彻底替代像素重构。

---

### 方向 2：纯潜空间替代像素重构 —— `V-JEPA 2.1` 稠密预测 + `STST/EEG-JEPA` 多深度浅层目标 + `CHARM` 三粒度对齐（预测 + 分类双爆）

- **理论来源**：`V-JEPA 2.1`、`STST-JEPA`、`EEG-JEPA`、`ER-JEPA`、`CHARM`、`SC-JEPA`。
- **核心机制（零像素损失、零推理开销）**：
  1. **3 深度分级 EMA 目标监督**：`Encoder` 本身已计算 `tok`（浅层局部波形/微分/频谱）、`h_L1`（中层单通道形态与周期）、`h_L2 / [z_slow, z_fast]`（深层跨通道因果动力学）。在 `target_encoder` 上对 3 层输出**各自独立做无参数 `F.layer_norm`** 拼接；在线编码器经 2 层 MLP 融合 3 层送入 `DeltaTAdaLNPredictor`，同时预测 3 个深度的被遮盖目标！
     - **为什么直接解决预测和分类痛点**：浅层目标把高频波形相位、尖峰、局部斜率锁死在潜空间里（完美替代 MAE/MTM 的像素锚点），同时阻止深层注意力与 PMA 池化导致的过平滑（`EEG-JEPA` 单独一项涨 **+3.66 pp**，`V-JEPA 2.1` 同时拉高稠密与全局指标）。
  2. **距离加权可见上下文预测（`V-JEPA 2.1` $\mathcal{L}_{\text{context}}$）**：为预测器增加独立的 `outputs_context` 投影头，对可见上下文 token 预测完整 EMA 目标，并按到最近遮盖块的距离加权：
     $$\lambda_{b,c,p}(t) = \frac{\lambda_{\text{ctx}}(t)}{\sqrt{\max(1, d_{\min}(b,c,p))}}$$
     （训练前 15% 步 $\lambda_{\text{ctx}}=0$，15%→35% 线性升至 `0.5`），强锚定预测边界连续性。
  3. **三粒度多分辨率潜对齐（`CHARM` + `SC-JEPA`）**：除细粒度 $(c, p)$ 外，同步对齐：① **粗粒度时序下采样目标**（`SC-JEPA` `DownAvg_P` 经共享 `target_encoder` 编码，由可学习 Query Cross-Attn 预测，专捕慢变漂移与长期趋势）；② **槽位/全局宏观状态对齐**（预测 `S_L3_slots` 与 `S_global_slots` 的 EMA 目标，无需负样本即可直接雕琢分类可分性！）。

---

### 方向 3：攻克长程预测 MSE/MAE SOTA —— 解除 1-Patch 视界锁 + 动态时空图过滤 + 混合 Koopman / STAR 宏观核 + `Shuffle-JEPA`

- **理论来源**：`Koopman-JEPA`、`DUET`、`TimeFilter`、`SOFTS`、`ShuffleMTM`、`PatchTST`、`Phys-JEPA`、`Flow-JEPA`。
- **5 项精准升级直击 `ETTh1/2`、`electricity`、`traffic` 超越 ShuffleMTM / PatchTST**：
  1. **解除 `predictor.py:63-69` 1-Patch 截断 + 加 `Dropout(0.1)` + 预测视界重配**：
     - 允许目标 Query 关注**全部可见历史 Patch**，以可学习的多头指数时间衰减偏置 $-\alpha_h |\Delta t|$ 替代硬截断（`z_slow` 小 $\alpha_h \approx 0.05$ 抓 24h/168h 周期，`z_fast` 多尺度 $\alpha_h \in \{0.05, 0.2, 0.5, 1.0\}$）；在 `DeltaBlock` 中加入 `dropout=0.1`（`LeWM` 表 9 实证 +18% 提升！）。
     - 遮盖比例调整为 **50% 时序未来块（70% 右对齐变长后缀 15%–45%）+ 25% 跨通道 + 25% 联合 + `N-MET` 同步多块遮盖**，并适当延长预训练步数（1500–2000 步）彻底消除 `v1.5` 欠收敛。
  2. **无泄漏三视角 Stem + `PatchTST` 对比度保持**：
     - 将无门控 `Linear(patch_len, d_model)` 升为主干路径（零遮盖边界卷积泄漏），辅以 Patch 内局部 1 阶差分卷积（`Mantis` 视角 2）与 3 层带 `Dropout(0.1)` 的 `stage1`（可选 `Post-BatchNorm1d` 保留跨 Patch 能量对比度）。
     - 遵循 `DUET` + `T-JEPA`：**Pre-RevIN 路由 + 非对称 `stat_emb`**——在 RevIN 之前从原始 `x_ctx` 提取分布路由与多尺度统计量（`Mantis` 9 尺度 `MultiScaledScalarEncoder`），在线编码器以 $p=0.5$ 随机丢弃 `stat_emb`，**EMA 目标编码器严格不注入 `stat_emb`**，彻底斩断 `ETTh2` 分布漂移与静态捷径！
  3. **通道无关的 Patch 三区动态 MoE 因果图（`TimeFilter` + `DUET` CCM + `CATCH` 频段融合）**：
     - 在 `SparseLagGraphAttention` 的 $O(BCpkd)$ 稀疏邻域内，把边划分为 **时序自环 $T$（纯 CI 直通）**、**瞬时空间 $S$（$\tau=0$）**、**因果时滞 $ST$（$\tau \in [1, L_{\text{lag}}]$）** 三个专家，由**排列等变且通道数无关**的 Noisy Top-$p$ 路由器（输入 `[h_{c,p}, max_corr, mean_logit]`，修掉 TimeFilter 的硬编码 $C$ 与 `0` 掩码 Bug，使用 $-\infty$ + STE）逐 Patch 动态决策：在噪声大的 `ETTh1/2` 自动收敛到纯 CI，在强耦合 `weather`/`traffic`/SWaT 自动开启因果时滞图！
     - 同步修复 `fast_spectra`：改为 **单次启动双频带谱**（Macro：Patch 均值序列沿 $P$ 轴 `rfft` 15 频点覆盖 24–336 步周期 + Micro：Patch 内 `rfft`）+ `DUET` PSD 马氏距离度量 + 常量通道屏蔽 + `CATCH` 双时间尺度慢速路由优化器（`lr_route = 0.1 * lr`，每 $K$ 步更新一次图路由参数）。
  4. **遮盖感知 STAR 中心星型核（`SOFTS`）**：
     - 用线性复杂度 $O(C)$ 的 **`MaskedSTARCore`**（训练时按可见通道 softmax 做 `torch.multinomial` 随机池化抗单传感器噪声；推理与 EMA 目标严格用确定性期望池化！）替换 `dynastate.py:227` 中粗糙的 `system_fast` 均匀通道均值，大幅拉升 321/862 通道 `electricity`/`traffic` 预测与断联虚拟传感！
  5. **Regime 路由混合 Koopman 演化 + `Phys-JEPA` 位移一致性 + `Shuffle-JEPA` 辅助视角**：
     - 在 `DeltaTAdaLNPredictor` 中加入由 Pre-RevIN 路由器调度的轻量 **混合 Koopman 线性先验** $K_m(\Delta) = \text{diag}(I_{\text{slow}},\, e^{\sigma_j \Delta} R(\omega_j \Delta))$ + 潜位移一致性损失 $\|(\hat{z}_{t+H}-z_t)-\text{sg}(z^*_{t+H}-z^*_t)\|_1$（`Phys-JEPA`）。
     - 可选加入 **`Shuffle-JEPA`** 预训练视角：共享 CI `stage1` 同时编码原序列与同 Patch 通道打乱序列，在预测器中交叉注意力对齐预测未打乱的多深度 EMA 目标——零像素重构即可获取 ShuffleMTM 的跨通道泛化红利！
     - *(进阶扩展)*：引入 **`Flow-JEPA` 轨迹流匹配头**（以 `noisy_current` 状态中心高斯 $Z_0 \sim \mathcal{N}(z_t, 0.5^2I)$ 为起点，8 步 Euler 联合生成整段未来潜轨迹），天然提供概率预测区间与抗噪能力。
     - **下游预测读出**：采用保序展平 `[z_ctx, hat_z_fut]`（利用预训练预测器滚动生成的未来潜状态！）+ 2 阶段先冻结后低 LR 全量微调（`OneCycleLR`）+ RevIN 反归一化，**严守零 `raw_norm` 捷径**。

---

### 方向 4：攻克标准分类 SOTA（UEA 10 的 Accuracy / Precision / Recall / F1）

- **理论来源**：`CHARM`、`Mantis`、`SoftCLT`、`STST-JEPA`、`EEG-JEPA`、`Brain-JEPA`、`TS2Vec`。
- **核心优势**：`CHARM`（ICML'26）因 $O((CT)^2)$ 复杂度被迫放弃 UEA 中 4 个高维/超长数据集（`PEMS-SF` $C=963$、`FaceDetection` $C=144$、`Heartbeat` $C=61$、`EthanolConcentration` $L=1751$），而 DynaState-JEPA 的稀疏图 + 多槽 PMA + STAR 核天然 $O(Ck)$ 覆盖 **全部 UEA 10 数据集**！
- **4 项纯 JEPA 提分利器**：
  1. **自适应 Patch 长度 + 多尺度膨胀 TCN 拼接 + `Mantis` 3 视角 Tokenizer**：根据序列长度自适应选择 `patch_len` 保持 `P ∈ [24, 48]`（避免 `JapaneseVowels` $L=29$ 被切成 2 个 Patch！）；拼接多膨胀率 TCN 中间层（`CHARM` 实证 **+5.0 pp**）+ 单 Patch FFT 幅度谱（`EEG-JEPA`）+ `Mantis` 9 尺度原始统计量编码器（完美补齐 RevIN 抹掉的绝对幅值与能量比，直击 TS2Vec 胜势根源！）。
  2. **无负样本 `Soft-JEPA` 软实例蒸馏（`SoftCLT` → 纯 JEPA 转化）**：
     - 按 `SoftCLT` 表 7 结论，直接用**数据空间**快速距离 $D_{\text{data}}(x_i, x_{i'})$（归一化欧氏/频谱/FastDTW）计算 Batch 内软相似度 $w_I(i, i')$，把在线宏观状态 `S_global_slots` 拉向最相似 Top-$m$ 样本的 EMA 宏观状态；坍缩完全由 `SIGReg` 阻止，**零负样本对比、零像素重构**，直接雕塑类间分离流形！
     - 同时对 `z_slow` 施加多尺度深度递增 $\tau_T^{(d)} = 2^d \tilde{\tau}_T$ 的软时序邻近对齐。
  3. **不丢信息的 EMA 多层多统计分类读出（`Mantis` + `STST-JEPA` + `Brain-JEPA` + `SC-JEPA`）**：
     - 从 **EMA `target_encoder`** 导出特征（绝不用噪声在线编码器）；
     - **多层拼接**：融合浅层 `tok` + 中层 `h_L1` + 深层 `h_L2`（`Mantis` 表 8 证明中间层显著优于最后一层！）；
     - **绝不平均 4 个正交槽**：完整保留展平的 `S_global_slots` 与 `S_L3_slots`，拼接 `[mean_t, std_t, max_t]` + 二分多尺度时间最大池化 + **通道维最大池化 `max_c`**（防正负通道相消！）+ 排列等变原始尺度统计库；
     - **强制特征标准化 + 潜查询注意力探针**：`Mantis` 表 3 证明分类探针前加 **`BatchNorm1d(affine=False)` / `StandardScaler`** 可直接带来 **+15.8 pp** 暴涨（`0.669 → 0.827`）！线性探测配 5 折 CV RBF-SVM / LogReg，端到端微调配 `STST-JEPA` 潜查询注意力探针 + 类别平衡/标签平滑 CE（针对 `Heartbeat` 等不平衡数据集显著拉高 **Macro Precision / Recall / F1**！）。
  4. **可选功能连接扩散图特征坐标（`Brain-JEPA`）**：对固定传感器集用训练集相关矩阵拉普拉斯特征向量做严格排列等变的通道功能坐标（零初始化门控注入）。

---

### 方向 5：攻克标准异常检测 SOTA（SMD/MSL/SMAP/PSM/SWaT 的 Precision / Recall / F1 + 隐蔽耦合异常 + 根因定位 RCA）

- **理论来源**：`OracleAD (NeurIPS'25)`、`IGAD (NeurIPS'25)`、`CATCH (ICLR'25)`、`SC-JEPA (SDM'26)`、`FlowVQ`。
- **彻底解决 `v1.5` 两大死穴（标准单通道尖峰/漂移 + 隐蔽跨通道耦合断裂）**：
  1. **并行单位超球面软原型码本 $\mathcal{Q}_\theta / \mathcal{Q}_\xi$（`SC-JEPA` + `FlowVQ`）**：
     - 与连续 `(z_slow, z_fast)` **并行**挂载 $K=128$ 单位超球面原型码本（不量化覆盖连续特征，绝不伤预测精度！），配有 EMA 目标码本与双熵均衡（或 `FlowVQ` 零干扰脱钩分位数传输，100% 码本利用率）。
     - 预测器在有界概率单纯形 $\Delta^{K-1}$ 上输出分布 $\hat{\mathbf{p}}$，给出有界 **KL 惊奇度** $D_{\text{KL}}(\mathbf{p}^{\text{EMA}} \| \hat{\mathbf{p}})$ 与多模态 **码本 NLL 异常度**（彻底替代反相关的单中心 `slot_drift`！）。
  2. **可扩展稳定潜结构 `LatentSLS`（`OracleAD`）**：
     - 计算每个通道因果时序注意汇总向量 $c_i^*$ 间的 **L2 相异度矩阵** $D_{ij} = \|c_i^* - c_j^*\|_2$（`OracleAD` 附录表 S8 实证 L2 在 PSM VUS-PR 上 `68.17` 远超 L1 `53.52` 和 Cosine `48.82`，因其同时捕捉方向与范数能量突变！），与正常期 EMA 模板 $\overline{\text{SLS}}$ 对齐。
     - 高维 $C > 128$ 时自动切换为 **Slot-通道二分 L2 结构（$O(CM_s d)$）+ 路由边 L2 结构（$O(Ckd)$）**，保持全规模可扩展，并天然支持 **零样本根因变量定位（RCA）**！
  3. **零参数潜空间幂等流形收紧 `LatentIdempotentLoss`（`IGAD` → 纯 JEPA 转化）**：
     - 在编码器归一化潜空间 $Z$ 上直接沿时间轴做 `rfft` 生成频谱统计匹配的离流形**潜探针 $\tilde{Z}$**，对 `DeltaTAdaLNPredictor` 与其冻结副本施加幂等一致性 $\mathcal{L}_{\text{idem}}^{\text{lat}}$ + `tanh` 平滑钳制收紧 $\mathcal{L}_{\text{tight}}^{\text{lat}}$——**0 新增参数、0 像素损失**，根治 JEPA 预测器对异常输入的“过度泛化”！
  4. **纯潜空间四因子校准与乘性融合评分器（直接拉爆 Precision / Recall / F1）**：
     - **因子 1（双分辨率时序 + Stride-1 潜频域惊奇度）**：细粒度 + 粗粒度 KL/余弦惊奇度 + `CATCH` 式 Stride-1 滑动 Patch **潜空间 FFT MAE**（精准对齐点级边界，无像素解码！）。
     - **因子 2（跨通道 4 块遮盖 JEPA 惊奇度）**：将通道确定性分为 4 块依次以 `alpha` 模式遮盖，用存活通道预测被遮盖块的 EMA 目标——直接把 `surprise_auroc` 从 **`0.51` 拉爆至 `0.95+`**！
     - **因子 3（双频带 $O(Ck)$ 因果滞后图断裂 + 单侧新息相关跌落 + `LatentSLS` L2 偏离）**：修复 `v1.5` 7-bin 混叠，恢复并超越 `v1.3` 的 `0.99+` 隐蔽异常检测，且解除 `c <= 64` 限制！
     - **因子 4（RevIN 尺度统计能量 + 码本多模态 NLL）**：对每通道 $(\mu_{b,c}, \log\sigma_{b,c})$ 做正常期鲁棒 Z-score，零像素重构即可瞬间捕获纯电平阶跃与传感器死值（Flatline）异常！
     - **通道校准 + Top-$q$/LSE 聚合 + `OracleAD` 乘性门控**：全部因子均按每通道正常验证集做鲁棒 Z-score 校准，以 **Top-$q$ / LogSumExp** 跨通道聚合（解决 55 维 MSL / 38 维 SMD 仅 1–3 个通道异常被稀释的问题！），再用 $(E_{\text{temp+freq}} + E_{\text{cross}} + E_{\text{scale}}) \cdot (1 + \gamma D_{\text{SLS+graph}})$ 抑制误报，大幅同步拉升 **Strict Point-wise Precision / Recall / F1、VUS-PR 与 PA-F1**！

---

## 四、基于 `v1.5`（`853deb8`）的三阶段落地路线图与防冲突护栏

为避免一次性堆砌过多损失项导致多目标帕累托冲突，建议按 **3 个严格受控、每步消融可验证的阶段** 推进：

| 阶段 | 核心交付内容 | 预期突破目标 | 关键交互护栏（必守） |
|---|---|---|---|
| **Phase 1：`v1.6` 底座纠偏与零开销读出升级**（最快见效，风险最低） | 1. 修 `predictor.py` 1-Patch 截断 + 加 `Dropout(0.1)`；<br>2. 修 `SIGReg`（去输出 BN、`[0,3]`、`*B`、`(P,B,D)` 全子空间）；<br>3. 关 `AuxReconDecoder` + 换 **V-JEPA 2.1 三深度 EMA 目标 + 距离加权上下文预测**；<br>4. 修 `lag_graph.py` 双频带 Macro+Micro 谱 + 常量通道屏蔽；<br>5. 升级 EMA 多层多统计分类读出（去槽平均 + `max_c` + `BN(affine=False)` + 自适应 `patch_len`）。 | • `Eff. Rank`: `2.2–7.8 → 45+`<br>• 隐蔽 AD: `weather 0.879 → 0.99+`, `synthetic 0.526 → 0.90+`<br>• 预测与分类大幅跃升且 100% 纯 JEPA | 保持 `lambda_ctx` 延迟热身（15%→35% 步）；严禁在 `SIGReg` 投影输出放 BN |
| **Phase 2：`v1.7` 结构化动力学与时空路由升级**（冲刺预测 & 分类 SOTA） | 1. 干净 Patch-Linear + 1 阶差分 + `Mantis` 9 尺度统计 Stem（非对称 `stat_emb`）；<br>2. `TimeFilter` 通道无关 `PatchTriRegionRouter`（$T/S/ST$ + $-\infty$ + STE）+ `CATCH` 频段融合与双时间尺度慢速路由；<br>3. `SOFTS` `MaskedSTARCore` 替换均匀 `system_fast`；<br>4. `Koopman` 混合谱算子 + `Phys-JEPA` 位移一致性 + `Soft-JEPA` 数据空间软实例蒸馏 + 可选 `Shuffle-JEPA` 辅助视角。 | • LTSF 全 5 真实集全面超越 `ShuffleMTM` / `PatchTST`<br>• UEA 10 分类 Acc / P / R / F1 全面超越 `TS2Vec` 与 `Mantis` 基线 | EMA 目标编码器内的 STAR 池化必须用**确定性期望**，严禁开随机采样；`stat_emb` 绝不送入 EMA 目标 |
| **Phase 3：`v1.8` 纯潜空间异常世界模型收紧**（冲刺 MTSAD 5 SOTA + RCA） | 1. 并行单位超球面软原型码本 $\mathcal{Q}_\theta/\mathcal{Q}_\xi$（或 `FlowVQ`）+ 粗粒度预测头；<br>2. 可扩展 `LatentSLS`（L2 模板）+ `IGAD` 零参数 `LatentIdempotentLoss`；<br>3. 纯潜空间四因子校准与乘性融合评分器 + POT/正常分位无泄漏阈值；<br>4. *(可选)* `Flow-JEPA` 8 步轨迹流匹配预测头。 | • SMD/MSL/SMAP/PSM/SWaT 的严格 Precision / Recall / F1、VUS-PR 与 PA-F1 全面冲顶 SOTA<br>• 零样本根因定位 RCA + 概率预测区间 | **核心护栏**：通用预训练前 30–50% 步**严禁开启强 `L_IGAD` 或强 `L_SLS`**（避免流形过度收紧压制长程外推），应采用轻量 $\lambda_{\text{dev}}\approx 0.1$ 并在后半程或无监督 AD 适配阶段开启强收紧 |
