# DynaState-JEPA（v1.5 → v1.9）全版本状态深度复盘与 v2.0 统一旗舰规划方案

> **编制依据**：综合 3 组专项研究子 Agent（架构与损失法医审计、三任务统一 SOTA 策略师、顶会 ICLR 领域主席审稿人）对源码与 100% 锁死 seed 统一基准（`results_v5_v19_{ltsf,cls,ad}`）的逐行核验结论。

---

## 一、v1.5 / v1.6 / v1.8 / v1.9 全版本状态全景表（100% 同口径锁死 Seed）

### 1.1 架构、开销与设计演进矩阵

| 维度 | `v1.5` | `v1.6`（纯 JEPA 极简主干） | `v1.8`（全量叠加版） | `v1.9`（平衡权重 + 细粒度版） |
|---|---|---|---|---|
| **是否纯 JEPA（零像素重构）** | 否（`AuxReconDecoder` `0.5→0.05`） | **是 (`use_recon=False`)** | **是 (`use_recon=False`)** | **是 (`use_recon=False`)** |
| **参数量（$L=336$）** | `1.24M` | `1.61M` | `1.92M` | `1.92M` |
| **训练步耗（RTX 4090）** | `142 ms/step` | `169 ms/step` | `212 ms/step` | `215 ms/step`（`ShuffleMTM` 的 `8.1×`） |
| **损失项数量** | 4 项 | **4 项**（多深度+ctx+slot+SIGReg） | **11 项**（叠加 MoE/disp/soft/proto/idem） | **11 项**（下调 5 项辅损权重） |
| **跨通道路由与混合门** | 残差滞后图，`cross_mix_gate=+1.0` ($\sigma=0.73$) | 残差双频带图，`cross_mix_gate=-2.0` ($\sigma=0.12$) | 非残差 `TriRegionMoE` + 确定性 `MaskedSTARCore` | 同 `v1.8` |
| **短序列分块 `patch_len`** | 固定 `12` | 固定 `12` | $L\le 192 \to 6$ | $L\le 160 \to 4$ |
| **`global_repr` 维度与属性** | **`176` 维**（在线编码，含 `stat_proj`） | **`756` 维**（EMA `target_mode=True`，无分块 LN） | **`1,556` 维**（8 块分块 LN） | **`1,972` 维**（10 块分块 LN） |
| **MTSAD 异常打分** | `0.85 z_rec + 0.15 z_lat` | `0.85 z_rec + 0.15 z_lat` | `0.85 z_rec + 0.15 z_lat` | `0.60 z_rec + 0.25 z_pred(棋盘) + 0.15 z_lat` |

---

### 1.2 下游三任务 + 护城河表现与核心短板定位

| 版本 | 预测（LTSF 6） | 分类（UEA 10） | 异常检测（MTSAD 5） | 物理护城河（Track A/C/D） | 一句话画像 |
|---|---|---|---|---|---|
| **`v1.5`** | **`weather` 全场 #1**（LP `0.2297`/FT `0.2251`）；`ETTh1/2` 与高维 `elec/traffic` 较弱 | LP **`63.05%` (#3，超 TS2Vec)**；`Ethanol` `60.1%`、`Face` `57.0%`、`SCP1` `85.3%` 全场 #1 | **Strict Point-F1 `0.3823` (#1 SOTA!)**、AUROC `0.6556`（`SWaT` `0.7553`、`SMAP` `0.5684`） | **白盒恢复最强**（`s_slow=+0.389`, `Regime=51.4%`, `OOD=0.303`, `weather` 断联 `0.609`、D-1 `0.947`、D-2 `1.070`） | **中低维物理直觉与紧凑表征最强，但高维与长程预测受限** |
| **`v1.6`** | **高维最强**：`electricity` FT **`0.1659`（横扫 ShuffleMTM）**、`traffic` 自研最佳（`0.4431`）；`ETTh1/2` 弱于 v1.8/v1.9 | LP `61.64%`（`Heartbeat` `68.29%` 自研最佳，短序列受 `p=12` 与无时序顺序限制） | **Legacy PA-F1 `0.8598` (#1 SOTA!)**（`SMAP` `0.9021`、`PSM` `0.9368`），AUROC `0.6462` | **高维护城河之王**：`electricity` OOD `0.381`、`traffic` OOD **`0.399`**、断联 **`0.406/0.399`**（碾压 ShuffleMTM `-0.035`） | **最干净、收敛最稳的纯 JEPA 脊柱，但缺少时序金字塔与 Koopman 动力学先验** |
| **`v1.8`** | **`ETTh2` 全场 #1**（LP `0.3301` / FT `0.3206`，$H=720$ 胜 ShuffleMTM `-0.041`）；高维略退 | LP **`63.22%` (#2，超 TS2Vec)**；**`PEMS-SF` `90.17%`（历史新高）** | AUROC `0.6463` / PtF1 `0.3741` / PA-F1 `0.8474`；**`PSM` `0.7015 / 0.5190` (#1)**、`MSL` PA-F1 `0.8839` | `ETTh2` OOD `0.202`、Track D-2 `1.089`；但 `s_slow=-0.308`、`traffic` OOD `-0.180` | **中低维动力学与高维分类很强，但 11 项损失与 `1,556` 维表征拖累了高维 OOD/断联** |
| **`v1.9`** | **`ETTh1` LP 4/4 横扫（`0.4093`）**、**`weather` 纯 JEPA FT 4/4 横扫（`0.2265`）**；`elec/traffic` 优于 v1.8 但仍不及 v1.6 | **全场 #1 SOTA（LP `64.10%`）**；`Handwriting` `31.53%`、`ArabicDigits` `92.72%`、`UWave` `77.50%` | AUROC `0.6425` / PtF1 `0.3690` / PA-F1 `0.8308`（`SWaT` PtF1 `0.6994`、`SMAP` PA-F1 `0.7428` 反退） | **`synthetic` D-1 `0.9409` (#1)**；但 **`s_slow=-0.506`**、`electricity` OOD `0.049`、D-2 `0.956 < 1` | **分类登顶与 ETTh1/weather 突破，但受 1,972 维膨胀与棋盘异常打分反噬** |

---

## 二、深度思考：3 个子 Agent 共同锁定的 5 个“源码级真相”

这轮多 Agent 深度法医审计揭示了一个极其重要的事实：**当前 4 代模型之间看似不可调和的“帕累托权衡”，绝大部分并不是纯 JEPA 的理论天花板，而是 5 个可被精确手术根除的工程/数学根因！**

### 真相 1：UEA “端到端微调（FT）”从未更新过任何主干权重（隐蔽评估 Bug）
- 在 `benchmarking/run_classification_benchmark.py:218`，FT 循环调用 `g = adapter.encode(xb)["global_repr"]`；但**所有 adapter 的 `encode()` 均带 `@torch.no_grad()`**，且 `v1.6–v1.9` 调用的是 `requires_grad=False` 的 `target_encoder`！
- 因此 UEA FT 实际上是在冻结特征上用 `nn.LayerNorm(d_global)` 训了 15 个 epoch 的线性头，导致所有模型 FT 反而比 Frozen LP 低 `~8%`（`EthanolConcentration` 甚至跌回 4 分类随机猜测 `25.86%`）。**修好这个对称接口 Bug 后，所有模型才能真正展示端到端微调能力。**

### 真相 2：`s_slow R²` 从 `+0.389` 崩塌至 `-0.506` 与高维 OOD/断联退化的 4 重根因
1. **欠定过拟合 + 硬编码欠正则 Ridge**：`synthetic`（$N_{\text{train}}=1,009$）与 `electricity/traffic`（$N_{\text{train}}=1,024$）下，`global_repr` 从 `176 → 756 → 1,556 → 1,972` 维（$D \approx 2N$），而 `evaluators.py:177` 调用 `ood_var_linear_probe(..., alpha=None)` 使用了硬编码 $\alpha = D/64 = 30.8$（实际需要 `1000–10000`），引发严重方差爆炸；
2. **`target_mode=True` 剥离了 `stat_proj`**：`s_slow`（$\phi=0.985$）的大部分信息在窗口均值 $\mu_c$ 里，而 `v1.6–v1.9` 评估走 `target_mode=True` 直接跳过 `stat_proj`，同时 `v1.8/v1.9` 还对 4 维 `scale_summary` 做了 `F.layer_norm`，抹掉了绝对幅值；
3. **慢子空间时间尺度分离消失 + 过度各向同性化**：`v1.6+` 移除了 `z_slow` 目标的因果 `avg_pool1d`，并对 `S_L3` 施加 `normalize_by_batch=False` 的强 SIGReg（有效梯度放大 $\sim 256\times$），`v1.8/v1.9` 又叠加 `16` 原型离散量化，打碎了连续慢变量线性可读性；
4. **`MaskedSTARCore` 跨通道数分布漂移 + `TriRegionMoE` 非残差凸混合**：训练期 `C=64` 上学的 `MaskedSTARCore` softmax 迁移到 `C=862`（`traffic`）时分母放大 $13.5\times$，同时全局广播直接摧毁了 Track D-2 的有向因果传播（区分比跌破 `1.0` 至 `0.956`）。

### 真相 3：`v1.9` 棋盘 `latent_anomaly_score` 为何反伤 `SWaT` Point-F1 与 `SMAP` PA-F1？
- `ad_results.json` 铁证：`v1.9` 在 `SWaT` 上的 `recon_only_auroc`（`0.8226`）其实高于 `v1.8`（`0.8221`），但加入 `0.25 * z_pred` 后：
  - **双向奇偶棋盘遮盖** `[1,0,1,0]`（`patch_len=4`）在预训练中从未出现过；
  - 对持续数百步的 `SWaT` 攻击，`t-4` 与 `t+4` 同为异常，双向插值误差接近 0，直接把点级 Recall 从 `0.576` 拉低到 `0.544`（Point-F1 `0.7202 → 0.6994`），只在起止边界冒尖（反而虚高 PA-F1）；
  - 对 `SMAP` 正常 0↔1 指令跳变，被遮住的 4 步无法由两侧插值，叠加在线 `target_mode=False` 与 EMA `target_mode=True` 的 `stat_proj` 失配，制造大量高分位误报，把 `SMAP` PA-F1 从 `0.9021 (v1.6)` / `0.8382 (v1.8)` 砸到 `0.7428`。

### 真相 4：`MSL` 全版本卡在 `0.51–0.52`（vs `TS2Vec` `0.6588`）的物理根因
- 实测数据集统计显示：`MSL` 中 **54/55 通道是二值开关指令（89% 窗口方差为 0）**，真正异常信号是 `ch0` 窗内突发方差（`ch0_sd` 单特征 AUROC 高达 **`0.7748`**），而窗均值与异常负相关（`0.4568`）；
- `RevIN(eps=1e-5)` 既抹平了 `ch0` 3.08 倍的异常方差，又把 89% 平坦二值通道上的微小抖动放大为 `15–30σ` 伪尖峰；同时 `run_anomaly_benchmark.py` 给多变量 `TS2Vec` 配了 55 个独立解码头，而单通道模型共用 1 个无 `RevIN.inverse` 的线性头。

### 真相 5：高维 `traffic`（862 通道）落后与 8 倍耗时膨胀的根因
- `data.py:213` 在 $C>500$ 时将 `batch_size` 限死为 `8`，导致 `HiddenBNProjector` 与 256-slice `SIGReg` 仅在 **8 个样本** 上估计特征函数（方差极大、表征秩塌陷）；
- `v1.7–v1.9` 叠加的 11 项损失与过多串行模块把单步耗时从 `142 ms (v1.5)` / `169 ms (v1.6)` 拖慢到 `215 ms`（`ShuffleMTM` 仅 `26 ms`），且在 800 步高维预算下分散了主干收敛。

---

## 三、顶会级（ICLR / NeurIPS）战略规划：从“4 个版本各赢一块”收敛为“1 个极简纯 JEPA 旗舰模型（v2.0）”

> **领域主席红线（必须严格遵守）**：顶会论文绝不允许跨任务挑选不同版本（`v1.5` 报异常、`v1.6` 报高维、`v1.9` 报分类）。**必须打造单一、精简、高速、100% 纯 JEPA（`use_recon=False`）的旗舰模型 `DynaState-JEPA v2.0`，一套权重配方通吃三任务 + 物理世界模型护城河！**

### 3.1 `DynaState-JEPA v2.0` 精简统一架构蓝图（做减法 + 精准手术）

1. **大刀阔斧做减法（回归 `v1.6` 极简 4 损脊柱，提速 2.5×）**：
   - **彻底移除**被 v5 消融证实拖慢收敛/破坏高维或因果的模块：`MaskedSTARCore`（破坏 D-2 因果方向与高维 softmax 迁移）、`TriRegionMoE`（非残差破坏高维 CI）、`HyperspherePrototypeHead`（打碎连续 `s_slow`）、`LatentSLS`、`soft_inst_loss`、`LatentIdempotentLoss`；
   - **仅保留 3 项被实证高 ROI 且完全 $C$-无关的纯 JEPA 增益**：
     - `v1.6` 残差双频带 `SparseLagGraphAttention` + 4 项核心纯 JEPA 损失（多深度 `pred` + `ctx` + `slot_align/ortho` + `SIGReg`）；
     - `StructuredKoopman` 跳跃先验 + 轻量 `disp_loss (0.10)`（驱动 `ETTh1/ETTh2` 全面反超）；
     - 零初始化门控的 `diff_patch_proj` + `CausalMicroTCN`（保留高频瞬态与斜率）；
   - **收益**：参数量从 `1.92M` 回落至 `~1.3–1.5M`，损失项从 11 项收敛为 **5 项**，单步耗时显著下降，且高维 800 步收敛速度回归甚至超越 `v1.6`。

2. **精准攻克 4 处核心瓶颈**：
   - **瓶颈 1（`traffic` 862 通道 & `B=8` SIGReg 饥饿）**：
     - 将 `SIGReg` 改为沿 `(B × C_sig)` 联合采样（即使 `B=8` 也能稳定提供 `64` 条独立轨迹），小 batch 下 `HiddenBNProjector` 自动切换 `LayerNorm`；
     - 将 `raw_patch_gate` 初始化升至 `1.0`（保证锐利峰值不被 `MovingAvgDecomp(kernel=9)` 模糊），并在 `Stage 1` 加入可插值相对/锚点位置偏置以锁定 24h/168h 周期相位。
   - **瓶颈 2（`s_slow` 白盒恢复 & Track D-2 反事实因果）**：
     - 恢复 `target_latents()` 中 `z_slow` 的轻量因果平滑（`k=2`），在 `target_mode=True` 中保留经过 25% 缩放 dropout 训练的窗口 `stat_proj`，让 EMA 慢状态天然携带连续宏观水位；
     - 去掉 `MaskedSTARCore` 全局广播，避免 `cross_mix_gate` 锁死在 `-2.0`（采用按相关度自适应门控），确保 `do(x_0 += 3.0)` 经由有向滞后图与 Predictor 推演后 **Causal Discrimination Ratio ≥ 2.0–3.0×**。
   - **瓶颈 3（UEA 10 分类冲刺 `67%+` LP & 修复真实 E2E FT）**：
     - 将 `global_repr` 从 `1,972` 维精准压缩回 **`~512` 维高信噪比紧凑表征**：采用**竞争槽位条件时序金字塔**（利用 `AttentivePMA` 4 个竞争槽位天然分离通道功能角色，严格保持通道置换不变性），并**去掉 `scale_summary` 上的 `F.layer_norm`**（改用 `asinh` 平滑压缩），一举同时拿回 `v1.5/v1.8` 在 `Ethanol/Face/PEMS-SF` 上的优势与 `v1.9` 在 `Handwriting/ArabicDigits` 上的暴涨；
     - 对所有模型统一修复 `run_classification_benchmark.py` 的 `@torch.no_grad()` FT Bug（新增可微 `encode_for_classification` + 训练集均值方差标准化替代 `LayerNorm(d)`）。
   - **瓶颈 4（MTSAD 5 `MSL` 破局 & 纯 JEPA 分布内异常打分）**：
     - 在 `RevIN` 引入软下界方差阻尼（`soft-floor` + `asinh` 平滑饱和），彻底根除 `MSL`/`SMAP` 89% 平坦二值通道上的 `30σ` 伪尖峰；
     - 废弃 `v1.9` 分布外双向棋盘打分，升级为**分布内连续块遮盖（`beta` 4 块）+ 跨通道留组遮盖（`alpha` 4 组）+ 含尺度感知的 `z_slow` 预测残差**——100% 纯 JEPA 潜空间同时捕获 `MSL` 窗内方差爆炸（`0.77` 信号）与 `SWaT` 持续稳态偏置（`0.81` 信号）！

---

### 3.2 分阶段执行计划与严格验收门禁（Go / No-Go Gates）

| 阶段 | 核心任务 | 预计耗时 | 量化验收门禁（不达标不进入下一阶段） |
|---|---|---|---|
| **Phase M0：评测基建纠偏** | 修复 UEA FT `@torch.no_grad()` Bug（全模型对称）+ `evaluators.py` 白盒 `s_slow` Ridge $\alpha$ 交叉验证对齐 + 补齐 Track D-1 原始滞后相关矩阵基线与非线性耦合攻击 | ~30 分钟 | 全部 adapter FT 梯度非零；`v1.9` UEA FT 从 `56.46%` 恢复至 `62%+`；单测 100% 通过 |
| **Phase M1：`v2.0-alpha` 极简减法融合** | 落地 `v1.6` 脊柱 + `Koopman/disp/MicroTCN` + `~512` 维紧凑槽位金字塔 `global_repr` + `s_slow` 平滑与 `stat_proj` 修复 + 去掉 `MaskedSTARCore/TriRegionMoE/Proto/SLS/Idem` | ~1 小时 | `s_slow R² > +0.30`；`electricity` FT $\le 0.166$；`traffic` OOD $> 0.35$；`ETTh1` LP $\le 0.410$；步耗下降 $\ge 25\%$；Track D-2 区分比 $> 2.0$ |
| **Phase M2：`v2.0-beta` 三大天花板突破** | 落地 `(B×C_sig)` 联合 `SIGReg` + 锐利 Stem（攻 `traffic`）；软下界 RevIN + 分布内 `beta+alpha` 潜空间世界模型异常打分（攻 `MSL` & MTSAD 5） | ~2 小时 | `traffic` LP 逼近/反超 `ShuffleMTM` (`0.434`)；UEA 10 LP $\ge 67.0\%$、FT $\ge 64\%$；MTSAD 5 严格 AUROC $\ge 0.675$、Point-F1 $\ge 0.390$、PA-F1 $\ge 0.870$ |
| **Phase M3：顶会投稿终表与完整消融** | 用 **单一旗舰 `DynaState-JEPA v2.0`** 跑完 3 种子（`42, 43, 44`）均值±标准差全量三任务 + 补齐 `TS-JEPA`、`TF-C`、`PatchTST`、`iTransformer` 基线 + 单旗舰 6 项留一消融表 + 动态因果图可视化 | ~4–5 小时（RTX 4090） | 单一纯 JEPA 模型在三任务 + 护城河全面立住，形成可直接投稿 ICLR/NeurIPS 的完整实验章节与 LaTeX 表格 |

---

### 3.3 论文叙事与定位建议（避免陷入纯预测内卷）

- **不建议定位**：单纯宣称“比 PatchTST/DLinear 在 LTSF 低 0.001 MSE”（DLinear 仅凭单层线性就在 5/6 个 LTSF 数据集上胜出，纯卷预测容易被审稿人质疑复杂度不划算）。
- **最强顶会定位（Spotlight / Oral 级别叙事）**：
  > **《Beyond Channel-Independent Pixel Reconstruction: Learning Coupled Physical World Models for Multivariate Time Series via Pure Latent JEPA》**
  1. **直击痛点**：现有多变量时序 SSL 陷入两极割裂——通道独立重构（`ShuffleMTM`/`TS-JEPA`）对跨通道物理盲视，而稠密对比（`TS2Vec`）在高维 $C=321\text{–}963$ 失效且缺乏预测动力学；
  2. **统一机制**：单一纯 JEPA 潜空间物理世界模型（零像素重构）= 稀疏因果滞后图 + Cayley 正交快慢子空间与竞争多槽 PMA + 无坍缩多尺度潜空间预测与 SIGReg；
  3. **双轴验证**：在**三大标准通用基准（预测 + 分类 + 异常检测）**上单模型全面领先/追平 SOTA（证明物理归纳偏置不牺牲通用精度），同时在**物理世界模型护城河（未见传感器解码、30%/50% 永久断联虚拟传感、隐蔽耦合断裂检测、反事实 `do()` 因果推演）**上展现通道独立模型在数学上无法企及的代差优势。
