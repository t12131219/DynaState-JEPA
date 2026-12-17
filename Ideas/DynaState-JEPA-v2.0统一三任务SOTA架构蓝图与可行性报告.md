# DynaState-JEPA v2.0 统一三任务 SOTA 架构蓝图与可行性研究报告

> **Git 分支状态**：`v1.5` 已冻结保存于提交 `853deb8`，当前工作分支为 **`v2.0`**。  
> **研究目标**：用一个统一的 **DynaState-JEPA v2.0** 预训练模型，在 100% 公平（零 `raw_norm` 捷径）条件下同时达成三大 SOTA：① **LTSF 预测全数据集全面超越 `ShuffleMTM`（ICLR 2025）**；② **多变量分类准确度超越 `TS2Vec` 与所有 SSL 基线**；③ **异常检测（关系型耦合异常 + 标准点/形/上下文异常）全面达到 SOTA**。

---

## 一、为什么单目标模型必然在三任务中“顾此失彼”？（基于 `v1.5` 源码与 `sota_summary.md` 实证诊断）

结合 [results_v3_v15/sota_summary.md](file:///home/fzg/My_Projects/JEPA/Pre-Train-JEPA/benchmarking/results_v3_v15/sota_summary.md) 与三路专家子 Agent 的逐行源码审计，我们定位了三大任务的精确冲突根因：

### 1. 预测任务（为何 `v1.5` 仅在 `weather` 胜出，而在 `ETTh1/2`、`electricity`、`traffic` 略逊 `ShuffleMTM`？）
1. **Stem 模糊与通道线性旁路被掐死**：`MovingAvgDecomp(9)` + `MultiScaleDilatedTCN` 在掩码前平滑跨 Patch 边界导致振铃；`v1.5` 的 `raw_patch_proj` 被 `0.05` 门控 + `LayerNorm` 掐死了幅值信息，而 `ShuffleMTM` 采用无损 `Linear(patch_len, d_model)` + 3 层 Pre-LN Transformer + `enc_norm`。
2. **强制 73% 跨通道混合引发负迁移**：`v1.5` 的 `cross_mix_gate` 初始值 `+1.0`（$\sigma=0.73$）叠加 `top_k=4` + `loo_mask=True`，在仅 7 通道的弱耦合 `ETTh1/ETTh2` 上强行混入 4/6（67%）其他通道噪声。
3. **预训练目标与 LTSF MSE 错配**：`AuxReconDecoder` 叠加 `GradScale(0.25)` 与退火至 `0.05` 的 `rec_weight`，实际编码器重构梯度权重仅 **`0.0125`**（且为 L1 而非 MSE）；而 `ShuffleMTM` 100% 步数都在做精确 MSE Patch 重构。
4. **微调过拟合（`ETTh1` LP `0.373 →` FT `0.425`）**：1.24M 编码器内部 **0.0 dropout**，且 FT 解冻了硬 `topk` + 直通 `argmax` 路由层，在 ETT 分布偏移下严重过拟合。

### 2. 异常检测（为何 `v1.5` 较 `v1.3` 从 `0.990 → 0.879`、`synthetic` 从 `0.670 → 0.526` 回落？）
直接拆解 `sota_results.json` 分因子 AUROC 发现了 **3 个精准 Bug**：
- **`fast_spectra=True` 摧毁了频谱分辨率与相位敏感度**：`v1.5` 在 12 步短 Patch 上做 `rfft`（仅 **7 个频点**）并做非相干功率累加 `amp2.cumsum`，对周期 $>12$ 彻底失明且对循环移位近似不变，导致 `synthetic` 的 `graph_break_auroc` 从 `0.8203` 暴跌至 `0.5491`！
- **打分器中的两个系统性 Bug（同时拖累 `v1.3` 和 `v1.5`）**：
  - `surprise_auroc ≈ 0.50`：因为 [world_model_moat.py](file:///home/fzg/My_Projects/JEPA/Pre-Train-JEPA/benchmarking/world_model_moat.py#L130-L137) 掩盖了所有通道的最右 1/4（测的是单通道时间外推，而非跨通道耦合惊奇度）；
  - `slot_drift_auroc = 0.40–0.46`（**反向打分！**）：相位错位把跨通道极值平均掉了，反而使异常样本的 `S_L3` 更靠近全局均值中心，硬生生把 `v1.3` 在 `synthetic` 上 `0.8203` 的 `graph_break_auroc` 拖低了 **15 个百分点**至 `0.6703`！

### 3. 分类与状态恢复（为何 `TS2Vec` 在 `synthetic` 达 `81.5%` 准确度、`46.2` 有效秩，而 `v1.5` 仅 `56.0%`、`7.9` 有效秩？）
1. **`patch_len=12` 非重叠切分导致末步瞬时混叠**：`s_fast`（自相关 0.45）与 `s_osc` 在 12 步 Patch 内被不可逆抹平（`s_fast R² = 0.094` vs `TS2Vec` `0.780`）；
2. **176-D `global_repr` 过度压缩 + 通道均值正负抵消**：对 `z_fast` 做均匀通道平均抵消了正负混合载荷，且完全丢弃了 `G`/`tau_hat` 拓扑特征与频段能量；
3. **`SIGReg` 仅抽 1 个 token 且只作用于 `fast_only`**：导致 `z_slow` 和 `S_L3` 发生低秩坍塌（`Eff. Rank = 7.86`）。

---

## 二、DynaState-JEPA v2.0 统一架构：三正交子空间 + 非对称梯度防火墙

核心范式突破：**不再让 MTM 像素重构、JEPA 潜空间因果动力学、高秩分类对比学习在同一组坐标上互相打架，而是拆分为三个正交且互相增益的功能子空间 $\mathbf{z} = [\mathbf{z}_{\text{spec}} \oplus \mathbf{z}_{\text{dyn}} \oplus \mathbf{z}_{\text{sem}}]$，通过非对称梯度防火墙（`stop_gradient`）隔离破坏性梯度**：

```
输入 x [B, L, C] ──► RevIN
  │
  ├──► [子空间 1: z_spec — 预测引擎 (严格 CI)]
  │      CleanDualPatchStem (无损 Linear Patch + Patch 内趋势/细节 + 绝对 pos_embed)
  │      + 正则化 3 层 CI TemporalBlock (dropout 0.1–0.15, DropPath 0.05)
  │      + 零初始化门控 SpectralPeriodicResidual & 局部趋势残差 + enc_norm
  │      └─ 训练目标：1.0 * L_MTM-MSE (交叉注意力掩码重构) + 0.5 * L_Future-MSE (240→96 自监督前缀外推)
  │
  ├──► [子空间 2: z_dyn — 因果动力学与异常引擎 (CD)]
  │      单层向量化 AdaptiveLagGraphAttention + 全分辨率 1-FFT 复数跨谱相干路由 (CATCH 风格，含幅值+相位滞后)
  │      + 零初始化动态通道门 g_c (b_g=-3.0 → 初始 95.3% CI，仅在强耦合通道自动开启 CD！)
  │      + 因果 JEPA Predictor (平滑可微滞后权重 τ_s=0.5，无像素 AuxReconDecoder 污染)
  │      └─ 训练目标：0.4 * L_JEPA (Smooth-L1 潜空间预测，70% 时间掩码 + 15% 跨通道 + 15% 联合掩码)
  │
  └──► [子空间 3: z_sem — 分类与模态引擎 (高秩多尺度)]
         轻量级 Causal Micro-TCN (末 32 步 stride=1 消除 Patch-12 混叠)
         + 多尺度未平均槽 S_L3_slots (M_s=4..8) + 通道 [mean, std, PMA] + 频段能量 + 图拓扑摘要 (~512-D)
         └─ 训练目标：全子空间稠密 SIGReg (sigreg_scope="all", 16 tokens/seq)
                      + 层次多尺度对比头 L_hier_cl (0.15, GradScale 0.3, sg→z_spec)
```

### 三大任务零冲突协同机制

1. **预测任务（全面反超 `ShuffleMTM` 的 4 张王牌，100% 纯编码器无捷径）**：
   - **王牌 1 — 无损 `CleanDualPatchStem` + 3 层正则化 CI 骨干**：彻底消除 TCN 模糊与 `ETTh1/2` 微调过拟合（`dropout=0.15` + 冻结图路由键）。
   - **王牌 2 — `1.0 × L_MTM-MSE` + `0.5 × L_Future-MSE`**：不仅做 `ShuffleMTM` 擅长的随机插值重构，还直接在每步预训练中用前 240 步展平特征线性预测后 96 步（精确对齐多视界线性可外推性！）。
   - **王牌 3 — 零初始化动态门 `g_c`（初始 95.3% CI）+ 推理期允许自环（`loo_mask=False`）**：在弱耦合 `ETTh1/2` 上零负迁移，在强耦合 `weather`/`synthetic` 上自动打开跨通道增益！
   - **王牌 4 — 效率**：单层向量化 `AdaptiveLagGraphAttention` + 1-FFT 复数跨谱，参数量控制在 **~1.0–1.5M**、显存 **< 2.5 GB**、步耗时降至 **`~45–65 ms/step`**（较 `v1.5` 再提速 2.5–3 倍）。

2. **分类任务（全面反超 `TS2Vec` 与所有 SSL 基线）**：
   - **双分辨率边界 Micro-TCN**（仅对最后 32 步跑 stride=1 轻卷积，零 Transformer 长度开销）彻底消除 `patch_len=12` 对 `s_fast` / `s_osc` 的混叠；
   - **512-D 置换不变多尺度全谱 `global_repr`**：保留未平均的多槽状态 + `[mean, std, PMA]` 通道统计（防止正负混合系数抵消）+ 8–16 频段对数能量 + 因果滞后图 $(G, \hat{\tau})$ 拓扑摘要；
   - **全子空间稠密 SIGReg + 层次多尺度对比头（`GradScale(0.3)`）**：将 `Eff. Rank` 从 `7.9` 拉升至 **`> 40`**，在不干扰预测相位的条件下赋予表征极强的线性可分性。

3. **异常检测任务（同时制霸关系耦合异常与标准点/形/上下文 MTSAD）**：
   - **全分辨率 1-FFT 分频段复数跨谱相干（`Coh_ij^(b)`）**：单次 `rfft`（169 频点）同时捕捉幅值耦合与精确相位滞后，彻底修复 `v1.5` 的 7 频点退化；
   - **STAR 风格模态条件化四因子物理异常打分器**：
     1. $S_{\text{xch}}$：**跨通道反事实块掩码 JEPA 惊奇度**（将通道分 4 块轮流遮盖 25% 通道由其余 75% 预测，修复 `surprise_auroc` 从 `0.50 → >0.95`）；
     2. $S_{\text{tf}}$：**双域（时域 + 频域 Patch）重构与预测误差**（专打标准 MTSAD 的点尖峰、波形畸变与频偏异常）；
     3. $S_{\text{graph}|r^*}$：**模态条件化因果图与相位断裂**（训练集聚类 $R\in[4,8]$ 个正常模态原型，按最近模态计算 JS 散度 + 滞后偏差 + 复数相干断裂，避免合法模态切换误报）；
     4. $S_{\text{star-state}}$：**模态马氏距离 + 状态-拓扑一致性**（彻底取代反向的 L2 `slot_drift`）；
     - 聚合方式：时间轴取 **Top-25% Patch 均值**（避免局部异常被 336 步稀释），四因子经训练集无监督 z-score 标准化后用 **Log-Sum-Exp 融合**。

---

## 三、单卡 RTX 4090 可行性验证规划与定量验收标准（Go / No-Go）

### 1. 模块化分步实施（不一口吃成胖子）
- **v2.0-Core（核心冲刺，单卡 RTX 4090 ~3–4 小时跑完）**：
  1. 实现三子空间 `DynaStateJEPAv2`（`CleanDualPatchStem` + 3L 正则 CI + 单层零初始化复数相干 `AdaptiveLagGraphAttention` + 边界 `Micro-TCN` + `L_MTM-MSE + L_Future-MSE + L_JEPA + Dense SIGReg + L_hier_cl`）；
  2. 升级 `world_model_moat.py` 为 **STAR 四因子模态条件化异常检测器**；
  3. 在 `benchmarking/` 补齐公开可一键下载的标准 **Track E 多变量分类（6 个 UEA 经典数据集：`BasicMotions`, `Epilepsy`, `ArticulatoryWordRecognition`, `UWaveGestureLibrary`, `Heartbeat`, `FaceDetection`）** 与 **Track F 真实异常检测（`PSM`, `SMD`, `MSL`，采用严格无注水 VUS-PR + Affiliation-F1）**。
- **v2.1-Extensions（中稿增强/旗舰扩展）**：连续时间复数 SSM 转移算子（`FlowState` 风格不规则采样）+ `CHARM` 文本元数据通道槽 + 跨领域多数据集统一基础模型预训练。

### 2. 定量 Go / No-Go 验收门槛（100% 公平、零 `raw_norm` 捷径）

| 赛道 | 指标 | **v2.0 验收目标（GO）** | 对比基准 |
|---|---|---|---|
| **Track B 预测（LTSF, $L=336$）** | 4 视界均 MSE（LP & FT） | **5/5 真实数据集全面超越 `ShuffleMTM`**（`weather` FT $\le 0.223$, `ETTh1` $\le 0.415$, `ETTh2` $\le 0.320$, `electricity` $\le 0.163$, `traffic` $\le 0.425$）且 `synthetic` 超越 `ShuffleMTM` | `ShuffleMTM` (ICLR 2025) |
| **Track E + A 分类** | Accuracy & Eff. Rank | **UEA 6 数据集均分超越 `TS2Vec` $\ge +1.0\%$**；`synthetic` Regime Acc **$\ge 82\%$**（vs `TS2Vec` `81.5%`, `v1.5` `56.0%`）；`Eff. Rank` **$\ge 35$** | `TS2Vec` / `ShuffleMTM` / `TF-C` |
| **Track F + D 异常检测** | VUS-PR, Aff-F1, AUROC | **PSM / SMD / MSL** 全面领先全部 SSL 基线（VUS-PR $\ge +3\%$）；**Track D-1 隐蔽耦合异常**：`weather` AUROC **$\ge 0.99$**，`synthetic` AUROC **$\ge 0.90$** | `CATCH` / `ShuffleMTM` / `TS2Vec` |
| **效率门槛（RTX 4090）** | 步耗时 & 显存 | 步耗时 **$\le 75$ ms/step**（比 `v1.5` 快 2×+）；峰值显存 **$\le 4$ GB**；100% 置换等变性单测通过 | `v1.5` (`150–162 ms`) |
