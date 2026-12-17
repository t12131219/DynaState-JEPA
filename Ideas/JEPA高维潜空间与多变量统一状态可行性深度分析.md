# JEPA 高维潜空间在“多变量统一系统状态”设想上的可行性深度分析与重构方案

> **分析对象**：[一些想法.svg](file:///home/fzg/My_Projects/JEPA/Pre-Train-JEPA/Ideas/%E4%B8%80%E4%BA%9B%E6%83%B3%E6%B3%95.svg)
> **文献基础**：全面精读 [Atricles](file:///home/fzg/My_Projects/JEPA/Atricles) 目录下全部 **30 篇去重核心论文**（覆盖 `jepa`、`math-jepa`、`model`、`ts-jepa` 四大板块，含 2022–2026 年前沿理论与多变量时序 JEPA 工作）
> **研讨机制**：采用“全量文献研读 → 三专家（高维潜空间数学理论家 / 多变量时序红队审稿人 / JEPA 架构设计专家）两轮交叉质询 → 共识收敛”深度研判

---

## 目录

1. [核心裁决摘要（Executive Verdict）](#1-核心裁决摘要executive-verdict)
2. [原图设想完整解构（`一些想法.svg`）](#2-原图设想完整解构一些想法svg)
3. [JEPA 高维潜空间的五大核心数学机制与可行性边界](#3-jepa-高维潜空间的五大核心数学机制与可行性边界)
4. [红队压力测试：原设想的五大结构性陷阱与反例](#4-红队压力测试原设想的五大结构性陷阱与反例)
5. [多 Agent 两轮深度研讨纪要与关键分歧收敛](#5-多-agent-两轮深度研讨纪要与关键分歧收敛)
6. [重构方案：DynaState-JEPA（极简充分核心 MVP v1）](#6-重构方案dynastate-jepa极简充分核心-mvp-v1)
7. [竞品对标与 2026–2027 顶会差异化护城河](#7-竞品对标与-20262027-顶会差异化护城河)
8. [MVP 实验验证路线、关键消融与训练诊断仪表盘](#8-mvp-实验验证路线关键消融与训练诊断仪表盘)
9. [30 篇核心文献全景索引与支撑矩阵](#9-30-篇核心文献全景索引与支撑矩阵)

---

## 1. 核心裁决摘要（Executive Verdict）

### 1.1 总结论：物理直觉高度成立，但原版“直接对齐 + 模式二选一”在数学上不可行，须经范式升级方可在 JEPA 高维潜空间落地

| 评估维度 | 原图设想可行性 | 核心理论与实证依据 | 必须执行的修正方向 |
| :--- | :---: | :--- | :--- |
| **底层假设**：多通道共同观测一个统一系统状态 $S_t$ | **有条件可行（强耦合系统高可行，弱相关系统失效）** | **正面**：`Time-JEPA`（监督部分变量提升未见变量 $\text{OOD}_{\text{var}}$ 解码）、`Koopman-JEPA`（JEPA 聚类纯度 65.5% vs AE 38.8%）、`Phys-JEPA`、`ER-JEPA`。<br>**反面**：`TFB`（低相关基准 CD 输给 CI）、`DUET`（单系统内也是稀疏软簇）、`V-JEPA 2`（未标定双视角混合掉点）、`TF-C`（多源混合 AUROC 0.98→0.73）。 | 从“全局全通道铁板一块的统一状态”修正为“**稀疏动态软簇耦合 + 共享慢不变量 $\oplus$ 通道快等变量正交解耦**”。 |
| **特征提取**：TFB 6 特征 / TF-C 时频 / 趋势与周期 | **存在范畴错误（不可直接平行对齐）** | `TFB` 6 特征是**窗口级标量元统计量**（如二值 ADF 检验）；`TF-C` 时频域是**信息等价双射视图**；趋势与周期是**加性正交分量**，彼此并非等价视图。 | 致密分解（Trend/Season/TCN）作前置结构化输入；`rFFT` 幅值作滞后不变路由；`TFB` 标量仅作**非对称辅助监督（SI Head）**。 |
| **模式 ①**（跨通道同特征对齐→聚合） | **原版不可行，升级后可行** | 对称 $\ell_2$ 滞后对齐经 Parseval 证明退化为**低通滤波且抹除因果方向**；早期池化引发 `STST-JEPA` 动态任务全跌与 `CHARM` +60.5% MSE；无约束全局通道注意力在 `Does JEPA Help` 中 4/5~6/6 掉点。 | 摒弃全通道对称拉近，改为**频域 Top-$k$ 稀疏软图 + 尖锐单峰滞后搬移 + 非对称条件预测**。 |
| **模式 ②**（同通道不同特征对齐→聚合） | **数学上高危不可行（仅双射视图例外）** | 对称对齐仅保留互信息交集 $I(A;B)$；强行拉近正交分量（如趋势 vs 周期，$I \approx 0$）必然导致信息毁灭或拟合纯噪声；且早期通道独立丢失跨变量协同。 | 彻底放弃正交特征间“拉近一致”；改用**正交子空间直和 + 深度层级分化（浅层 CI $\to$ 中层跨通道 $\to$ 深层统一状态）**。 |
| **三大底部约束**（滞后 / 多时段 / 动态软连接） | **核心创新亮点（极具顶会价值）** | 精准击中现有顶会工作空白：`CHARM (ICML 2026)` 的滞后与门控依赖静态文本且显存 $O(C^2T^2)$ 爆炸（72.7GB）；`DUET (KDD 2025)` 为纯监督预测器缺乏潜空间世界模型能力。 | 统一抽象为**非对称 Volterra 条件转移算子**，配 **LOO $\gamma$-双交叉掩码** 与 **无参 Top-$k$ Sparsemax** 防复制捷径与门控坍塌。 |

### 1.2 分场景可行性地图

- **🟢 高可行（最具顶会突破潜力）**：**中/强耦合多变量物理与生理系统的状态世界模型**——如多导联生理监测（ECG / EEG / ICU 生命体征：血压、心率、血糖、血氧）、热力学/环境传感（Jena Climate：温湿气压风速）、工业设备工况监控与异常预测（SWaT / PSM / UCI Hydraulic）、以及 **$\text{OOD}_{\text{var}}$ 未见传感器零样本解码、抗噪/时变滞后推理**。
- **🟡 中等可行（必须经范式强修正）**：**常规多变量时序预测（PEMS、Solar、Traffic、Electricity、Weather）**——必须解耦等变动态子空间并引入局部等变锚点（退火重建 / DSS），严禁时间维均值池化，否则极易出现 `Phys-JEPA` 与 `Does JEPA Help` 揭示的短期预测负迁移（输给监督基线与 DLinear）。
- **🔴 不建议硬上 JEPA**：**低相关性、近似随机游走的金融/弱耦合基准纯点预测（Exchange、NASDAQ、ETTm2 短期点预测）**——跨通道并不存在物理统一潜态，强加跨通道 JEPA 状态对齐大概率导致负迁移。

---

## 2. 原图设想完整解构（`一些想法.svg`）

经完整解析 [一些想法.svg](file:///home/fzg/My_Projects/JEPA/Pre-Train-JEPA/Ideas/%E4%B8%80%E4%BA%9B%E6%83%B3%E6%B3%95.svg) 的全部 XML 节点与视觉结构，原设想由**核心假设、双聚合模式、三大底层约束**三部分构成：

### 2.1 原文核心逻辑
> “同一份时序数据记录的是当前某个物体、某个行为或某个空间的‘状态’（例如温度、湿度、气压、风速描述房间的‘适宜程度’状态；血压、心跳、血糖、氧含量描述人的‘健康’状态）。因此一份数据集的所有通道都处于或为了描述同一个状态。于是可以提取固有特征（如 TFB 的 6 个特征、TF-C 的时域和频域、ST-MTM / TEMPO 的周期性和趋势性），然后要么‘不同通道的同种状态尽量接近或一致’（模式①），要么‘同一通道的不同特征所表达的状态尽量接近或一致’（模式②），最终聚合为一个统一的同一状态。”

### 2.2 两种候选模式与三条约束的结构映射

```mermaid
flowchart TB
    subgraph M1["原图模式①：Feature-First（跨通道同特征对齐 → 聚合）"]
        direction LR
        C1["多通道原始时序<br/>(C 条通道)"] --> F1["每通道提取 K 种固有特征<br/>(红/绿/蓝/黄条纹)"]
        F1 -->|"按同种特征跨通道汇集并拉近一致"| S1["K 个特征级统一状态块<br/>(红/绿/蓝/黄)"]
        S1 -->|"聚合"| U1["最终统一状态<br/>(适宜度/健康度)"]
    end

    subgraph M2["原图模式②：Channel-First（同通道异特征对齐 → 聚合）"]
        direction LR
        C2["多通道原始时序<br/>(C 条通道)"] --> F2["每通道提取 K 种固有特征<br/>(红/绿/蓝/黄条纹)"]
        F2 -->|"同通道不同特征拉近一致"| S2["C 个通道级状态块<br/>(紫色)"]
        S2 -->|"跨通道聚合"| U2["最终统一状态<br/>(适宜度/健康度)"]
    end

    subgraph Constraints["底部三大真实动力学约束（最具物理洞察）"]
        K1["① 关联性存在时间滞后性<br/>(黄色 t 指向蓝色 t+Δ)"]
        K2["② 存在多时间段影响<br/>(多个历史窗共同作用于目标段)"]
        K3["③ 变量与时间点贡献不等且时变<br/>(动态虚实权重 → 需要软连接)"]
    end
```

---

## 3. JEPA 高维潜空间的五大核心数学机制与可行性边界

要回答“JEPA 的高维潜空间在这个 IDEA 上是否可行”，不能停留在直观类比，必须直面 2025–2026 年 JEPA 数学理论（`When Does LeJEPA Learn a World Model?`、`LeJEPA`、`LeWorldModel`、`Flow-JEPA`、`Koopman Invariants`、`SC-JEPA`）建立的五条硬边界。

### 3.1 线性可辨识性与“2 倍时间尺度谱隙定理”
设底层统一物理状态为 $S_t \in \mathbb{R}^N$，多通道观测经未知非线性混合生成 $X_t = g(S_t) + \epsilon_t$，编码器 $f_\theta: \mathcal{X} \to \mathbb{R}^M$ 的复合映射为 $h = f_\theta \circ g$。

1. **高斯 OU 线性可辨识与近似界（`When Does LeJEPA Learn a World Model?`, NeurIPS 2026, Thms 1–3）**：
   当底层潜态服从平稳独立高斯 Ornstein-Uhlenbeck (OU) 转移 $S_{t+\Delta} = \rho S_t + \sqrt{1-\rho^2}\eta_t$ 时，对齐损失 + 各向同性高斯正则（`SIGReg`）的唯一全局最优解将真实状态恢复至正交群 $h(S) = Q S\ (Q \in O(N))$；由 Mehler 展开，第 $d$ 阶非线性 Hermite 分量的相关性被衰减为 $\rho^d$：
   $$\mathcal{L}_{\text{align}}(h) = 2\sum_{\mathbf{d} \neq \mathbf{0}}\big(1 - \rho^{|\mathbf{d}|}\big)\|c_{\mathbf{d}}\|^2$$
   当近似满足对齐间隙 $\delta$ 与白化误差 $\varepsilon$ 时，恢复误差满足：
   $$\mathbb{E}\big[\|h(S) - Q S\|^2\big] \le D + (\varepsilon + D)^2, \qquad D = \frac{\delta}{2\rho(1-\rho)}$$
   - **警示 1（高斯唯一性，Thm 2）**：由 Sturm-Liouville 谱理论，高斯是唯一保证第一特征函数为仿射的分布；真实非高斯多峰轨迹（如异常突变、开关工况、RL 策略轨迹）会导致线性可辨识度 $R^2$ 从 **0.95 暴跌至 <0.5**。
   - **警示 2（病态分母 $\rho(1-\rho)$）**：无论是极慢趋势（$\rho \to 1$）还是极快抖动（$\rho \to 0$），在固定步长下 $D \to \infty$，条件数爆炸。

2. **最致命的尺度冲突——2 倍演化速率谱隙定理（App. F）**：
   若系统同时包含衰减率为 $K_\alpha$ 的快、慢潜变量（$\rho_\alpha = e^{-K_\alpha \Delta}$），要在一个潜空间内同步线性提取所有一阶坐标，所有一阶基的特征值必须严格大于任意慢变量的二阶 Hermite 谐波特征值：
   $$\min_\alpha e^{-K_\alpha \Delta} > \max_\beta e^{-2K_\beta \Delta} \iff \max_\alpha K_\alpha < 2 \min_\beta K_\beta$$
   **现实冲击**：在用户的场景中，宏观慢趋势（血糖/室温昼夜变化）与高频振荡（心率波动/阵风）的演化速率差高达 $10\times \sim 10^3\times \gg 2$！若把它们混在同一个均质 JEPA 高维潜空间下以固定步长 $\Delta$ 对齐，编码器会**优先把维度分配给慢变量的二阶/三阶非线性多项式 $H_2(S_{\text{slow}}), H_3(S_{\text{slow}})$，直接挤占并丢弃快变量的一阶线性表征**！

### 3.2 高维潜空间的维度失配（$M \gg N$）与 Two-Room 陷阱
定义嵌入协方差矩阵特征值的参与率（Participation Ratio）：
$$\text{PR}(\Sigma_Z) = \frac{\left(\sum_{i=1}^M \lambda_i\right)^2}{\sum_{i=1}^M \lambda_i^2}$$
- 当编码器输出维 $M$ 远大于底层统一状态的真实物理本征维 $N$（例如“房间适宜度”或“12 导联心脏电偶极子”的本征维 $N \ll 512$）时，盈余维度 $M-N$ 会面临两难陷阱：
  1. **无强正则 $\implies$ 低秩坍塌**：`Phys-JEPA` 揭示 Vanilla TS-JEPA 有效秩仅 **5 / 128**；`SC-JEPA` 揭示去掉码本后 Top-5 奇异值吸收 **91–100%** 方差，SWaT 异常检测 AUC 崩至 **50.00**（随机猜测）。
  2. **强施各向同性高斯正则 $\mathcal{N}(0, I_M)$ $\implies$ 低维流形被强行球面化撕裂**：`LeWorldModel` 揭示的 **Two-Room 陷阱**表明，把低本征维物理系统强压入 $\mathcal{N}(0, I_{192})$ 后，虽然线性探针 $r=0.996$，但规划成功率反跌至 87%（vs 97–100%）；`ER-JEPA` 也证实 $d=384$ 优于 $d=768$。
  3. **高维法空间噪声集中（Off-Manifold Fragility）**：$M \gg N$ 时，各向同性扰动有 $(M-N)/M$ 的能量落在真实流形的法空间上，导致 `V-JEPA 2.1` 观察到高维 JEPA 潜空间加噪即离流形，`Flow-JEPA` 观察到 LeWM 在局部 OOD 噪声下规划成功率从 **86% 暴跌至 67%**。

### 3.3 Koopman 不变量 vs 等变量悖论（解释为何 JEPA 擅长“状态”却易伤“预测”）
由《Koopman Invariants in TS-JEPAs》(Ruiz-Morales et al., AAAI 2026)，在线性预测器 $M$ 与 Koopman 算子 $(\mathcal{K}_\Delta \psi)(S_t) = \mathbb{E}[\psi(S_{t+\Delta}) \mid S_t]$ 下，JEPA 损失严格分解为：
$$\mathcal{L}_{\text{JEPA}}(f, M) = \underbrace{\mathbb{E}\big[\|M f(S_t) - (\mathcal{K}_\Delta f)(S_t)\|^2\big]}_{\text{均值 Koopman 预测误差}} + \underbrace{\mathbb{E}\big[\|f(S_{t+\Delta}) - \mathbb{E}[f(S_{t+\Delta}) \mid S_t]\|^2\big]}_{\text{内在随机性误差}}$$
- **Theorem 3.4**：当且仅当编码器学到特征值 $\nu = 1$ 的 **Koopman 不变量**（宏观工况/状态指示函数 $\chi_i$）且 $M \approx I$ 时，两项误差同时归零。这从第一性原理证实了用户的直觉——**JEPA 天生倾向提取宏观状态不变量（房间适宜度/健康工况）**。
- **预测悖论**：然而任何随时间演化的等变模态（周期振荡与阻尼衰减 $\mathcal{K}_\Delta \varphi_k = \nu_k \varphi_k,\ |\nu_k| < 1$），即使预测器完美拟合均值项，其内在随机性项仍恒正：
  $$(1 - |\nu_k|^2)\,\text{Var}(\varphi_k) > 0$$
  纯潜空间 JEPA 梯度因此天然排斥动态预测模态！这直接解释了：
  - `T-JEPA` 中标准 I-JEPA 位置识别 R@1 高达 **88.8%**，但动态转移检索 Transition R@1 暴跌至 **7.8%**；
  - `Phys-JEPA` 中 Vanilla TS-JEPA 在 Electricity/Traffic 的 $H=24$ 短期预测输给监督基线与 DLinear；
  - `Does JEPA Pretraining Help TS Forecasting?` 中 JEPA 对不同骨干产生高达 **>25pp 的正负分化**。

### 3.4 对称 $\ell_2$ 对齐的互信息交集原理（为何模式②必然坍塌）
对两视图 $(A, B)$ 施加对称拉近损失 $\mathbb{E}[\|Z_A - Z_B\|^2]$ 叠加方差约束，其不动点满足交替条件期望 $Z_A^* = \mathbb{E}[Z_B^* \mid A]$，信息容量受数据处理不等式严格封顶于互信息交集：
$$I(Z_A; Z_B) \le I(A; B)$$
- **双射视图成立**：`TF-C` 对齐时域与频域之所以可行，是因为傅里叶变换为双射（$I(X; \mathcal{F}(X)) = H(X)$）。
- **正交分量崩塌**：趋势性 $T_t$ 与周期性 $S_t$ 满足频带直和正交分解 $X_t = T_t + S_t + R_t$（$\langle T, S\rangle = 0$）。在模式②中强行要求 $z_{c,\text{trend}} \approx z_{c,\text{seasonal}}$，相当于消灭全部单特征特有信息，仅提取微弱甚至为零的互信息交集——无正则时坍塌为常数，强施 `SIGReg` 时被迫拟合伪随机噪声。

### 3.5 时间滞后下对称 $\ell_2$ 对齐退化为低通滤波器的 Parseval 证明
设通道 $i, j$ 共享信号 $u(t)$ 但存在物理滞后 $\tau \sim p(\tau)$，即 $z_i(t) = u(t),\ z_j(t) = u(t-\tau)$。由 Parseval 定理，无预测器的对称 $\ell_2$ 对齐损失在频域精确等于：
$$\mathcal{L}_{\text{sym}} = \mathbb{E}_{\tau, t}\big[\|z_i(t) - z_j(t)\|^2\big] = \frac{1}{\pi}\int_{-\infty}^{\infty} \underbrace{\big(1 - \text{Re}\,\varphi_\tau(\omega)\big)}_{W(\omega)}\,\|\hat{u}(\omega)\|^2\,d\omega$$
其中 $\varphi_\tau(\omega) = \mathbb{E}[e^{-i\omega\tau}]$ 为滞后特征函数：
1. **破坏性低通滤波**：低频 $\omega \to 0$ 时 $W(\omega) \approx \frac{1}{2}\mathbb{E}[\tau^2]\omega^2 \to 0$，高频 $|\omega| \gtrsim \pi/\bar{\tau}$ 时 $W(\omega) \approx 1$。最小化 $\mathcal{L}_{\text{sym}}$ 必然迫使编码器砍掉所有高于 $1/\bar{\tau}$ 的高频动态；
2. **因果箭头擦除**：$1-\cos(\omega\tau)$ 是关于 $\tau$ 的偶函数，完全无法区分“$i$ 导致 $j$（$+\tau$）”与“$j$ 导致 $i$（$-\tau$）”。

因此，只要存在底部约束①（时间滞后），就**必须用非对称滞后条件预测算子 $P_\phi(\cdot; \Delta\tau, W_t)$ 替代对称拉近对齐**（这与 `LeJEPA` Sec 2.1“非对称视图必须保留 Predictor”完全一致）。

---

## 4. 红队压力测试：原设想的五大结构性陷阱与反例

综合多变量时序红队审稿人的严苛审查，若直接按 `一些想法.svg` 的原版逻辑实现与投稿，将在以下 5 个环节遭遇致命阻击：

### 4.1 固有特征选型的范畴错误
| 特征来源 | 数学本体类型 | 原图误用后果 | 正确角色 |
| :--- | :--- | :--- | :--- |
| **`TFB` 6 特征** | 窗口/数据集级**标量元统计量**（Trend/Season 方差比、二值 ADF、Shifting 中位数、Transition 协方差迹、Catch22 PCC） | 毫无时间对齐维度，二值 ADF 信息量仅 1 bit，强行对齐破坏流形几何（`Time-JEPA` `+Law` 致 MAE 恶化 +5.6%/+8.5%） | 仅作深层潜状态的**非对称辅助回归目标**（参考 `LaT-PFN` SI Head） |
| **`TF-C` 时域 & 频域** | **双射酉变换视图**（注意 `TF-C` 丢弃了相位） | 仅偏重全局分类、损伤局部预测；丢弃相位导致对时间滞后失明 | 用 `norm(rFFT)` 频域幅值做**滞后不变通道相似度发现**（`DUET` CCM），主干保留完整时序/相位 |
| **`ST-MTM` / `TEMPO` 趋势与周期** | **加性正交分解分量** | 拉近对齐会彻底销毁互补信息（模式②死穴） | 作为**正交因子化输入/子空间**，各自绑定匹配预测步长 |

### 4.2 模式①与模式②的各自死穴（为何不是“二选一”）
- **模式①四死穴**：(1) 弱相关/异质通道负迁移（`TFB`、`DUET`、`V-JEPA 2` 未标定视角）；(2) 跨通道滞后相位被低通抹平（`ER-JEPA` 同步池化局限）；(3) 浅层早期池化瓶颈（`STST-JEPA` 全部 4 个动态任务退化、`V-JEPA` 平均池化掉 16–17 pts、`CHARM` 时间均值池化预测 MSE 暴增 +60.5%）；(4) 踩中全局稠密跨通道注意力在 JEPA 下的负迁移区（`Does JEPA Help`: iTransformer 4/5 掉点、ASTGCN 6/6 掉点 -10.36%、STAEformer 5/6 掉点 -5.45%）。
- **模式②三死穴**：(1) 正交特征拉近引发零互信息坍塌；(2) 通道独立编码阶段丢失跨通道×跨特征×跨时间高阶耦合（如 $A$ 通道高频突变触发 $B$ 通道滞后趋势拐点）；(3) 落入全局静态分类陷阱，丧失局部波形保真（`V-JEPA 2.1` 揭示无局部约束的 JEPA 将 token 退化为全局 state registers）。

### 4.3 三大底部约束在 JEPA 下的“捷径与坍塌”陷阱
1. **滞后性 $\to$ 跨通道复制捷径（Cross-Channel Copy Shortcut）**：单通道/异步随机掩码下，预测器直接从相邻未掩码通道平移抄答案（`ECG-JEPA`、`V-JEPA`、`Brain-JEPA`）。
2. **多时间段 $\to$ 绝对位置捷径 & 非 i.i.d. 批次扭曲 & 滚动漂移**：缺乏随机裁剪导致编码器退化为位置索引表（`TS2Vec` App. B.2）；同一序列相邻窗口拼成一个 batch 会令 `SIGReg` 将单一工况强行撑满 $\mathcal{N}(0, I)$（违背 `LeJEPA` Thm 2/6）；单步自回归滚动在噪声下误差指数放大（`Flow-JEPA` 86%→67%）。
3. **动态软连接 $\to$ 门控坍塌捷径（Gating Collapse，最高危！）**：
   - 当软连接权重 $G_{ij}(p)$ 与 JEPA 预测损失联合优化时，网络会迅速发现“完美捷径”：**把所有权重压注在自环 $G_{ii}=1$ 或最平滑、最慢变的 1–2 个“最易预测通道”（如恒定室温）上，将高频突变但决定健康/异常的关键通道（如心律失常尖峰）权重清零！**
   - 此外，若元数据/特征统计量对称输入 Online 与 EMA Target 双端，会诱发静态查表捷径（`T-JEPA` 必须对 Online 做 50% dropout 且 EMA Target 完全 metadata-free）。

---

## 5. 多 Agent 两轮深度研讨纪要与关键分歧收敛

本分析组织了三位专业子 Agent（`LatentSpaceTheorist`、`RedTeamTSCritic`、`JEPAArchitect`）开展两轮实质性交叉辩论。第一轮暴露出的**三大核心分歧**在第二轮质询中完成了彻底收敛：

| 核心分歧议题 | 第一轮交锋 | 第二轮交叉质询与最终共识 |
| :--- | :--- | :--- |
| **分歧 1：架构复杂性与多损失悬崖** | `JEPAArchitect` 初稿提出了含 **9 项损失** 的大而全方案（DSS + ctx-dense + SIGReg + VCReg + Codebook + SI Head + 退火重建 + gate reg + lag cycle）；`RedTeamTSCritic` 尖锐指出这踩中了 `LeWorldModel` / `MC-JEPA` ($\alpha=0.1$ 悬崖) / `STST-JEPA` (temporal loss 暴涨 4×) 的调参死穴，会被批为“缝合怪”。 | **彻底执行奥卡姆剃刀瘦身**：三方一致收敛为 **仅含 3 项不可再删核心损失（仅 2 个可调权重 $\lambda_{\text{sig}}, \lambda_{\text{rec}}$）** 的极简核心 MVP v1！门控防坍塌改用**无参 Top-$k$ Sparsemax + LOO $\gamma$-掩码**结构化实现（0 权重）；其余 6 项（Flow-JEPA、Codebook/FlowVQ、SI Head、Cycle Consistency 等）全部剥离为特定下游任务的可选 Plug-ins。 |
| **分歧 2：子空间切分能否真防 2 倍速率串扰** | `JEPAArchitect` 初稿将潜向量切为 $[z^{\text{slow}}, z^{\text{osc}}, z^{\text{res}}]$ 但挂在同一个 $\Delta t$-AdaLN 预测目标下；`LatentSpaceTheorist` 严格反驳：共享单一 $\Delta$ 时慢变量的二阶 Hermite 仍会跨子空间泄漏挤占快变量，且 `SIGReg` 可能把快等变模态白化为噪声。 | **确立“二元子空间-步长硬绑定（Subspace-Horizon Binding）”**：精简为 $z = [z^{\text{slow}}, z^{\text{fast}}]$，强令 $z^{\text{slow}}$ 仅预测**长跨度粗目标 $\Delta_{\text{long}} = 4\Delta_0$**、$z^{\text{fast}}$ 仅预测**短跨度细目标 $\Delta_{\text{short}} = \Delta_0$**（使等效自相关率 $e^{-K_{\text{slow}}\Delta_{\text{long}}} \approx e^{-K_{\text{fast}}\Delta_{\text{short}}}$ 落入 $<2$ 谱隙安全区），且用几何步长金字塔规避真实系统 $K_\alpha$ 未知的工程暗礁。 |
| **分歧 3：理论优雅 vs 工程落地 & 论文定位** | `RedTeamTSCritic` 质疑理论家的通用 Volterra 核在非高斯突变（SWaT/PTB-XL）与未知本征维 $N$ 下自由度爆炸，并警告若主打纯 LTSF MSE 将在 ETTh1/Weather 上陷入与 DLinear/DUET 的无解内卷。 | **锁定“尖锐单峰滞后近似 + 系统状态世界模型”定位**：用低温退火 Straight-Through 单峰滞后搬移（All-Pass Shift）在 $O(CkPW)$ 下近似一阶滞后核并消除 Parseval 低通畸变；叙事定位于**滞后感知、稀疏动态软图的系统状态 TS-JEPA 世界模型**，靠**滤噪聚类、$\text{OOD}_{\text{var}}$ 零样本变量解码、抗噪/滞后推演**三大数学护城河降维打击纯监督模型。 |

---

## 6. 重构方案：DynaState-JEPA（极简充分核心 MVP v1）

基于三方共识，我们将用户 `一些想法.svg` 的核心物理直觉升维为结构极其干净、数学完全自洽的 **DynaState-JEPA (MVP v1)**。

### 6.1 核心范式：深度层级分化 × 速率归一化二元正交子空间

不再在“模式①”和“模式②”之间二选一，而是让**单通道多尺度形态（升级版模式②） $\to$ 稀疏滞后跨通道交互（升级版模式①） $\to$ 统一系统状态涌现**沿网络深度自然演进（呼应 `EEG-JEPA` 发现的自发深度分层），并在潜空间显式拆分慢不变量与快等变量：

![DynaState-JEPA 架构全景图](./DynaState-JEPA-Architecture.jpg)

```mermaid
flowchart LR
    X["多变量输入 X (B,C,T)"] --> Stem["CI 结构化分解 + 多尺度膨胀 TCN<br/>(保留相位与局部形态)"]
    Stem --> S1["Stage 1: 浅层 CI 1D-RoPE<br/>(严格通道独立，无早期池化)"]
    S1 --> S2["Stage 2: 频域 Top-k 稀疏路由<br/>+ 尖锐单峰滞后搬移 O(CkPW)"]
    S2 --> Split{"速率归一化正交子空间<br/>z = [z_slow, z_fast]"}
    Split --> Slow["z_slow (宏观工况不变量 ν≈1)<br/>经 PMA 汇聚统一系统状态"]
    Split --> Fast["z_fast (细粒度动态等变量 ν≠1)<br/>保留通道级局部相位与瞬态"]
    Slow -->|"绑定 Δ_long + LOO γ-掩码"| Pred["共享窄瓶颈 Δt-AdaLN Predictor"]
    Fast -->|"绑定 Δ_short + LOO γ-掩码"| Pred
    Pred -->|"L1 预测损失"| EMA["EMA Target Encoder<br/>(全上下文输入 + Output Masking)"]
    Fast -->|"BN Projector + 全局 i.i.d. Batch"| SIG["L_SIGReg (仅 λ_sig)"]
    Slow & Fast -->|"GradScale + 余弦退火 λ_rec(t)"| Dec["轻量辅助重建头 (防静态过不变)"]
```

### 6.2 三大底部约束的原生态潜空间解法

1. **约束 ①（跨通道时间滞后）$\to$ 频域幅值 Top-$k$ 路由 + 尖锐单峰滞后搬移（$O(CkPW)$）**
   - **滞后不变拓扑粗筛（借鉴 `DUET`）**：利用 $|\mathcal{F}\{x(t-\tau)\}| = |\mathcal{F}\{x(t)\}|$ 对通道窗口提取实谱幅值 $F_c = \|\text{rFFT}(X_c)\|_2$，以可学习马氏距离 $d_{\text{freq}}(i,j) = (F_i - F_j)^\top L_M L_M^\top (F_i - F_j)$ 为每个通道筛选 Top-$k$ 候选耦合邻居 $\mathcal{N}_k(i)$（从根源砍掉低相关通道噪声并将 $C^2 \to Ck$）。
   - **All-Pass 尖锐单峰滞后搬移（破解 Parseval 低通退化）**：仅在 $j \in \mathcal{N}_k(i)$ 与有限滞后窗 $\tau \in [-W, W]$ 内计算结合 1D-RoPE 与低秩相对滞后偏置的打分：
     $$s_{ij}(p, \tau) = \frac{\big\langle \text{RoPE}_p(W_q h_{i,p}),\; \text{RoPE}_{p+\tau}(W_k h_{j, p+\tau}) \big\rangle}{\sqrt{d_k}} + u_i^\top V_\tau v_j$$
     对滞后轴 $\tau$ 施加**低温退火（$\tau_s: 1.0 \to 0.1$）Straight-Through 尖锐单峰权重**，近似单位冲激无损相移而非宽窗平滑平均，同时以 $O(CkPW)$ 复杂度正面击败 `CHARM` 的 $O(C^2 T^2)$（72.7GB VRAM）显存墙。

2. **约束 ②（多时间段影响）$\to$ 直接全对 $\Delta t$-AdaLN 预测器 + 二元步长硬绑定**
   - 借鉴 `T-JEPA`，Predictor 摒弃脆弱的 1-step 自回归滚动，直接接收多个可见历史时间窗并通过显式相对时间差 $\Delta_m = t(p_{\text{tgt}}) - t(p_m)$ 驱动 **AdaLN-Zero** 调制键值表征，一次前向叠加多时间段影响、消除 rollout 误差累积。
   - 同步实施 **Subspace-Horizon Binding**：$z^{\text{slow}}$ 绑定长跨度粗目标 $\Delta_{\text{long}} = 4\Delta_0$（配合 `SC-JEPA` 风格粗尺度平均靶向），$z^{\text{fast}}$ 绑定短跨度细目标 $\Delta_{\text{short}} = \Delta_0$，令等效自相关率 $\rho_{\text{slow}}^{\text{eff}} \approx \rho_{\text{fast}}^{\text{eff}}$ 满足 2 倍谱隙安全条件。

3. **约束 ③（动态可变软连接）$\to$ 无参稀疏软图 + LOO $\gamma$-双交叉掩码（0 权重封死门控坍塌）**
   - 通道边权由当前时间片隐藏状态动态内容打分与频域马氏先验共同生成，经 **Top-$k$ Sparsemax**（结构化强制稀疏与有界分布，避免引入额外门控超参）输出时变非对称软连接 $G_{ij}(p)$；深层统一系统状态经可学习多查询 **Attentive PMA**（借鉴 `STST-JEPA` + `V-JEPA`）对变量与时间点联合软汇聚。
   - **四重反捷径硬锁**：
     1. **Leave-One-Out (LOO) $\gamma$-双交叉掩码（借鉴 `Brain-JEPA`）**：预测目标通道 $i$ 在未见时段 $p'$ 的潜状态时，强行掩盖通道 $i$ 自身上下文并置零自环 $G_{ii} \equiv 0$，逼迫激活真实跨通道滞后连边；
     2. **随机通道 Dropout（15%–30%）**：打破单一“主导/平滑通道”垄断；
     3. **Output Masking（借鉴 `I-JEPA` +11.2pts）**：EMA Target Encoder 始终输入完整未掩码全通道序列且严格 Metadata-Free，仅在输出层切片提取目标，防止门控反向操纵目标；
     4. **骨干预测兼容性铁律（借鉴 `Does JEPA Help`）**：采用 CI 分解 TCN + 稀疏滞后图混合 + 窄瓶颈 Predictor（$D \in [192, 384],\ D_p = D/2$），绝不使用无约束全局稠密通道注意力（避开 iTransformer / STAEformer 退化区）。

### 6.3 极简充分目标函数（仅 3 项核心损失、2 个可调权重）

$$\mathcal{L}_{\text{MVP}} = \underbrace{\mathcal{L}_{\text{SH-JEPA}}^{(L_1)}}_{\text{子空间-步长绑定 }L_1\text{ 预测}} + \lambda_{\text{sig}}\,\underbrace{\mathcal{L}_{\text{SIGReg}}\!\Big(\text{BN}\big(\text{MLP}(z^{\text{fast}})\big)\Big)}_{\text{单权重残差防坍塌（全局 i.i.d. Batch）}} + \lambda_{\text{rec}}(t)\,\underbrace{\mathcal{L}_{\text{recon}}^{\perp}\!\Big(D_\theta\big(\text{GradScale}_\rho([z^{\text{slow}}, z^{\text{fast}}])\big),\, X_{\mathcal{M}}\Big)}_{\text{余弦退火辅助重建（防静态过不变，}\lambda_{\text{rec}}: 0.5 \to 0.05\text{）}}$$

- **为什么仅保留这 3 项就数学完备？**
  1. **$\mathcal{L}_{\text{SH-JEPA}}^{(L_1)}$**：使用 $L_1$ 损失（条件中位数抗尖峰离群值，借鉴 `V-JEPA`），在 EMA 目标加 LayerNorm（不加 L2-norm 以保留幅值）上完成跨通道滞后与多时段预测；
  2. **$\mathcal{L}_{\text{SIGReg}}$（$\lambda_{\text{sig}} \approx 0.05 \sim 0.1$）**：**严格仅作用于经过 BatchNorm Projector 的 $z^{\text{fast}}$**（借鉴 `Phys-JEPA` + `LeWorldModel`，避免扭曲低本征维慢物理状态流形 $z^{\text{slow}}$），且 DataLoader **强制跨序列/跨窗口全局打乱采样**满足 `LeJEPA` i.i.d. 批次假设；
  3. **$\mathcal{L}_{\text{recon}}^{\perp}$**：独立浅解码器子空间的余弦退火辅助重建（借鉴 `T-JEPA` + `SC-JEPA`），在训练前期锚定高频相位与局部双 Lipschitz 保真、将 Transition R@1 从 <10% 拉升至高动态敏感度，后期退火至 0.05 让位给高阶系统状态表征。
- **可选任务插件（Plug-ins，不污染核心主干）**：
  - *离散工况/工业异常插件*：在 $z^{\text{slow}}$ 挂低维 Soft Regime Codebook（`SC-JEPA`）或 $d_q=8$ Product-FlowVQ（`FlowVQ` + stop-grad）；
  - *强随机/高噪长程推演插件*：Stage-1 训稳编码器后，冻结或低 LR 接入 Stage-2 多步联合 Conditional Flow Matching（`Flow-JEPA`，8 步 Euler）；
  - *物理/统计量可解释性插件*：在深层全局状态挂轻量非对称 SI Head 回归连续 TFB 统计量（`LaT-PFN`），或在中层加前向-后向滞后循环一致性检测传感器脱耦（`MC-JEPA`）。

### 6.4 下游双轨读取接口（化解“状态表征 vs 精细预测”冲突）

| 下游任务轨道 | 读取潜空间源 | 聚合方式与硬禁令 |
| :--- | :--- | :--- |
| **轨道 A：系统状态表征**<br>（工况分类、异常预测、健康评估、$\text{OOD}_{\text{var}}$ 解码） | 深层统一系统状态 $S^{(L_3)}$ + $z^{\text{slow}}$（可拼接浅/中/深多深度特征） | ✅ **多层 Attentive Probing**（`V-JEPA` 证其比冻结 AvgPool 高 **+16–17 pts**）<br>❌ 禁止简单全局 Mean Pooling |
| **轨道 B：多变量精细预测**<br>（短/长程 MTS Forecasting） | **末尾时间片编码器状态 + Predictor 未来推演状态拼接** $\big[h_{c,P}^{(L_1)},\ h_{c,P}^{(L_2)},\ P_\psi(H_{\text{ctx}}, \Delta_H)\big]$（借鉴 `V-JEPA 2`），全量保留 $z^{\text{fast}}$ | ✅ **严格 Last-Timestep Readout + RevIN**<br>❌ **绝对禁止时间维 Mean Pooling**（避开 `CHARM` 表 24 预测 MSE 暴增 +60.5% 灾难） |

---

## 7. 竞品对标与 2026–2027 顶会差异化护城河

相比 [Atricles](file:///home/fzg/My_Projects/JEPA/Atricles) 中最接近的四篇 2025–2026 顶会工作，升级后的 **DynaState-JEPA** 具备极其清晰的差异化切入点：

| 对比维度 | `DUET` (KDD 2025) | `Phys-JEPA` (2026) | `EEG-JEPA` (2026) | `CHARM` (ICML 2026) | **DynaState-JEPA (本重构方案)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **预训练范式** | 纯监督预测 | 预测 + 潜物理 JEPA | 多深度掩码 JEPA | 多分辨率 JEPA | **速率归一化正交子空间 JEPA** |
| **动态跨通道软连接** | ✅ 频域 Gumbel 软聚类 | ❌ 固定窗口编码 | ❌ 固定 19 导联拓扑 | ⚠️ **静态文本驱动** | ✅ **无文本、内容+频域时变稀疏软图** |
| **跨通道滞后显式建模** | ⚠️ 仅滞后不变聚类 | ❌ 无 | ❌ 轴向 Criss-Cross | ⚠️ **$O(C^2 T^2)$ 爆显存 (72.7GB)** | ✅ **尖锐单峰滞后搬移 $O(CkPW)$** |
| **破解快慢 2× 速率串扰** | ⚠️ 双专家线性分解 | ⚠️ 仅物理/残差拆分 | ⚠️ 隐式多深度 | ❌ 未显式解耦 | ✅ **$[z^{\text{slow}}, z^{\text{fast}}] \leftrightarrow (\Delta_{\text{long}}, \Delta_{\text{short}})$ 硬绑定** |
| **$\text{OOD}_{\text{var}}$ 跨变量泛化 & 滤噪世界模型** | ❌ 无 | ⚠️ 依赖领域物理量 | ✅ 脑电域内 | ✅ 依赖文本描述 | ✅ **无文本原生支持缺失/未见变量推理** |

**提炼为论文 Abstract 的 2 个硬核核心贡献**：
1. **速率归一化正交子空间 JEPA**：以 $[z^{\text{slow}}, z^{\text{fast}}]$ 与 $(\Delta_{\text{long}}, \Delta_{\text{short}})$ 硬绑定 + 单权重分治 SIGReg + 退火重建锚点，同时化解 `When Does LeJEPA` 的 2 倍演化速率串扰与 `Koopman` 不变性-预测性悖论。
2. **滞后不变动态稀疏软图注意力**：以频域幅值 Top-$k$ 路由 + 尖锐单峰局部滞后搬移 + LOO $\gamma$-掩码，将显存复杂度由 `CHARM` 的 $O(C^2 T^2)$ 压至 $O(CkPW)$，在无文本先验下原生捕获内容驱动、时变、带滞后的跨通道系统耦合。

---

## 8. MVP 实验验证路线、关键消融与训练诊断仪表盘

### 8.1 分层验证基准（拒绝纯刷单一预测表，突出世界模型不可替代优势）
1. **白盒合成基准（Synthetic Coupled Lag-Regime Suite）**：构造 $C=12$ 通道、由 3 维底层隐状态（慢趋势 + 周期工况切换 + 噪声）驱动的观测，注入已知时变滞后 $\tau^*_{ij}(t) \in [0, 8]$、多时段影响核及阶段性传感器脱耦段——直接量化隐状态线性恢复 $R^2$、滞后估计误差 $|\hat{\tau}-\tau^*|$ 与动态图 AUC。
2. **四象限真实基准**：
   - *强相关物理环境（“房间适宜度”原型）*：Jena Climate（温湿气压风速）、PEMS04/08、Solar；
   - *生理与工业工况/异常（“人体健康”原型）*：PTB-XL、SWaT、PSM；
   - *低相关防负迁移压力区*：ETTh2、ETTm2、Exchange（检验稀疏软路由是否能自动退化为 CI、**绝不负迁移**）；
   - *杀手级泛化测试（`Time-JEPA` $\text{OOD}_{\text{var}}$ 协议）*：隐藏 25% 通道，测统一潜状态对**未见物理变量**的零样本线性解码 $R^2$。

### 8.2 五组必做核心消融矩阵
1. **Exp 1（范式证伪）**：原图模式①全通道拉近 vs 原图模式②正交特征拉近 vs 单一均质空间 JEPA vs **二元步长绑定 DynaState** $\to$ 验证白盒快/慢变量恢复 $R^2$ 是否如 2 倍谱隙定理预测分化。
2. **Exp 2（三大约束拆解）**：同步 CI Baseline $\to$ `+频域 Top-k 稀疏路由` $\to$ `+尖锐滞后搬移` $\to$ `+Δt-AdaLN & LOO γ-掩码` $\to$ 证明高相关基准显著增益、低相关基准 $\ge$ CI Baseline、滞后恢复误差显著下降。
3. **Exp 3（极简 3 项损失防坍塌验证）**：无正则 Vanilla JEPA vs 全空间无差别 SIGReg vs **仅 $z^{\text{fast}}$ SIGReg + 退火重建** vs 关闭 i.i.d. 全局打乱 $\to$ 监控有效秩、SWaT AUC 与 Transition R@1。
4. **Exp 4（特征角色 & 骨干兼容性）**：TFB 统计量对称输入 vs 非对称 SI Head vs 硬方程 Loss；iTransformer（反例） vs DynaState 稀疏结构化骨干。
5. **Exp 5（双轨 Readout & 插件收益）**：表征任务对比 MeanPool vs Attentive Probe；预测任务对比 Time MeanPool vs Last-Step Enc+Pred Concat；按需评测 Stage-2 Flow-JEPA 在 $1\sigma$ 噪扰下的长程推演收益。

### 8.3 训练期 6 项硬核诊断仪表盘（第一时间捕获隐性坍塌）
1. **分空间有效秩（Effective Rank）与 Participation Ratio（$\text{PR}$）**：分别监控 $z^{\text{slow}}$ 与 $z^{\text{fast}}$，杜绝 `Phys-JEPA`（5/128）与 `SC-JEPA`（Top-5 占 95%+）式坍塌；
2. **$\Delta t$ 打乱灵敏度 & Transition R@1（`T-JEPA` 协议）**：随机打乱 $\Delta t$ 若损失变化微弱或 Transition R@1 < 30%，立刻预警“静态过不变坍塌”；
3. **门控健康度（Self-Loop Ratio、行熵、工况切换边权方差）**：确认动态软图真正随工况切换而非锁死在单一平滑通道；
4. **跨层 CKA 分化矩阵（`EEG-JEPA` 协议）**：确认浅/中/深层呈现清晰层级语义演进（打破 L1–L12 CKA=0.92 停滞）；
5. **$\text{OOD}_{\text{var}}$ 线性解码 $R^2$**：直接校验“统一系统状态”哲学假设是否成真；
6. **无标签代理相关性 $\mathcal{L}_{\text{pred}} / \lambda_{\text{sig}}^{0.4}$（`LeJEPA` 指标）**：用于无监督早停与模型筛选。

---

## 9. 30 篇核心文献全景索引与支撑矩阵

以下完整覆盖 [Atricles](file:///home/fzg/My_Projects/JEPA/Atricles) 中全部 30 篇去重论文及其在本可行性研判中的精确证据定位：

### A. 数学理论与潜空间几何（`math-jepa/`，6 篇独立论文）
1. **When Does LeJEPA Learn a World Model?** (Klindt, LeCun, Balestriero, *NeurIPS 2026*) — 线性可辨识 Thm 1–4、高斯唯一性、**2 倍各向异性速率谱隙失效 (App. F)**、Participation Ratio 维度诊断。
2. **LeJEPA** (Balestriero & LeCun, *arXiv 2025*) — $\mathcal{N}(0, sI_K)$ 极小极大最优探针风险、Epps-Pulley SIGReg 有界梯度、**i.i.d. 批次前提**、$\text{loss}/\lambda^{0.4}$ 无标签选模。
3. **LeWorldModel** (Maes et al., *arXiv 2026*) — 端到端单 $\lambda$ SIGReg、Post-LN BatchNorm Projector、**Two-Room 低本征维过撑陷阱**、单帧速度不可解码。
4. **Flow-JEPA** (Huo, Song, Luo, *arXiv 2026*) — 揭示非坍塌潜空间在 OOD 噪声下自回归漂移（86%→67%）、多步联合状态中心 CFM、强调需先确定性热身。
5. **VICReg** (Bardes, Ponce, LeCun, *ICLR 2022*) — 逐分支方差/协方差防坍塌、非对称多模态兼容（1D 音频↔2D 频谱）、**Expander 隔离保护互补信息**、避免 L2-norm 抹除幅值。
6. **Transporting Quantiles to Codebook (FlowVQ)** (Zeng & Shi, *NeurIPS 2026*) — Sobol 分位数 PF-ODE 实现 100% 码本利用率、适配低维子空间 ($d\in[8,14]$) 乘积量化。

### B. 核心视觉 JEPA 范式（`jepa/`，5 篇）
7. **I-JEPA** (Assran et al., *CVPR 2023*) — **EMA Target Output Masking (+11.2 pts)**、多块语义掩码、窄瓶颈 Predictor 原则。
8. **V-JEPA** (Bardes et al., *arXiv 2024*) — 抗尖峰 $L_1$ 潜损失、双尺度长短掩码、100% 时间轴掩码防复制、**Attentive Probing (+16–17 pts over AvgPool)**。
9. **MC-JEPA** (Bardes, Ponce, LeCun, *arXiv 2023*) — 共享金字塔联合学习慢内容 + 快运动、**多尺度相关体 + 前向-后向循环一致性遮挡掩码**、延迟启动与独立低 LR 经验。
10. **V-JEPA 2** (Assran et al., *arXiv 2025*) — 因子化 3D-RoPE、渐进上下文长度冷却、Encoder+Predictor 拼接预测、**未标定双视角混合掉点警示**。
11. **V-JEPA 2.1** (Mur-Labadia et al., *Meta FAIR Tech Report 2026*) — 揭示掩码 JEPA 上下文退化为全局 register、**距离加权密集上下文损失 + Deep Self-Supervision (DSS)**、高维潜空间离流形脆弱性。

### C. 时序模型基准、SSL 与动力学理论（`model/` 5 篇 + `ts-jepa/` 关键理论 2 篇）
12. **TFB** (Qiu et al., *PVLDB 2024*) — 6 个特征的精确标量元统计定义；揭示 CD vs CI 严格依赖变量相关性。
13. **TF-C** (Zhang et al., *NeurIPS 2022*) — 时频双射一致性成立边界；丢弃相位偏重全局分类；**4-to-1 异构预训练 AUROC 0.98→0.73 警示**。
14. **DUET** (Qiu et al., *KDD 2025*) — 揭示单系统内部通道亦呈稀疏软聚类；**`norm(rFFT)` 频域幅值滞后不变拓扑 + Gumbel-Softmax 稀疏通道掩码** + 双聚类路由。
15. **ShuffleMTM** (*ICLR 2025 under review*) — 合成滞后基准证实跨视图 Patch 注意力可捕滞后；均匀混洗在纯全局趋势场景伤害短期预测。
16. **TS2Vec** (Yue et al., *AAAI 2022*) — 多尺度层级对比；警示过度不变性增强伤时序（-1.5%～-3.3%）及**无随机裁剪致位置捷径坍塌**。
17. **Does JEPA Pretraining Help Time Series Forecasting?** (Feng et al., *arXiv 2026*) — **>25pp 骨干分化实证**：JEPA 稳定提升结构受限混合骨干（FEDformer/Crossformer/STGCN），稳定损害全局稠密注意力（iTransformer/ASTGCN/STAEformer）。
18. **Koopman Invariants in TS-JEPAs** (Ruiz-Morales et al., *AAAI 2026*) — 严格证明 JEPA 全局最优收敛于 **$\nu=1$ 遍历工况不变量**，揭示“宏观状态发现 vs 动态点预测”根本悖论。

### D. 时序与多模态传感 JEPA 实践（`ts-jepa/`，其余 12 篇）
19. **Phys-JEPA** (Nie et al., *arXiv 2026*) — 潜状态拆分为 $[z^{\text{phy}}, z^{\text{res}}]$ 且**仅对 $z^{\text{res}}$ 施 SIGReg**；揭露 Vanilla TS-JEPA 有效秩坍塌至 5/128 且短期预测输给监督基线。
20. **SC-JEPA** (He et al., *arXiv 2026*) — 连续 MSE JEPA 去码本后 AUC 崩至 **50.00**；软原型码本 + 退火重构 + 细→(细+粗)多尺度非对称目标的严格非坍塌界。
21. **Joint Embeddings Go Temporal (TS-JEPA)** (Ennadir et al., *NeurIPS 2024 WS*) — 极简单变量 JEPA 长程滚动抗漂移但短程输给 AR、纯 EMA 对学习率敏感。
22. **LaT-PFN** (Verdenius et al., *arXiv 2024*) — **System Identification (SI) Head** 回归固有生成参数的范式、双子上下文对比教注意力忽略干扰通道、$\mu$P+StopGrad 稳定技巧。
23. **Time-JEPA** (Li et al., *arXiv 2026*) — **统一物理潜态最强正面实证（$\text{OOD}_{\text{var}}$ 未见变量泛化）**；验证抗 0.8s 滞后与 $1\sigma$ 噪声；证实硬物理定律 Loss（`+Law`）反而恶化预测。
24. **T-JEPA** (Peng et al., *arXiv 2026*) — **全对直接 $\Delta t$-AdaLN 预测**、Online 50% Metadata Dropout + Metadata-Free Target 防捷径、混合 MAE+JEPA 将 Transition R@1 由 7.8% 拉升至 **87.5%**。
25. **ER-JEPA** (Siwon Kim, *arXiv 2026*) — 两阶段层级 ECG JEPA（同步通道池化→时间 JEPA）；警示无权 `AvgPool` 擦除滞后、级联 JEPA ~1% 坍塌、$d=384>768$。
26. **ECG-JEPA** (Sehun Kim, *Neural Networks 2027*) — CroPA 交叉注意力 + 同步多导联掩码防复制捷径；极强抗噪性；揭示轴向注意力阻断一步跨通道滞后交互。
27. **Brain-JEPA** (Dong et al., *NeurIPS 2024*) — 功能梯度位置编码（BGP）与 **$\alpha/\beta/\gamma$ 双交叉时空掩码**（直接驱动跨通道滞后推理）。
28. **EEG-JEPA** (Li et al., *arXiv 2026*) — 多深度目标监督（L3/L6/L9/L12）+ VCReg 自发涌现“浅层单通道统计→中层形态→深层跨通道关系”的清晰分层（打破单层 CKA=0.92）。
29. **STST-JEPA** (Segal et al., *arXiv 2026*) — **PMA 多查询软聚合**（$O(C)$ 复杂度）；实证早期通道池化引发静态特征与动态任务的剧烈目标冲突及多损失失衡。
30. **CHARM (Giving Sensors a Voice)** (Dutta et al., *ICML 2026*) — 多尺度膨胀 TCN + 显式相对滞后偏置 $\Delta[i,j,q-p]$ + 稀疏非对称门控 $G_d[i,j]$ + 三层级联合状态 JEPA；实证时间均值池化致预测 MSE 暴增 +60.5% 及 $O(C^2 T^2)$ 显存瓶颈。
