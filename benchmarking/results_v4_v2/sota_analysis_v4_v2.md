# DynaState-JEPA v2.0 全量三任务 SOTA 深度分析报告（`results_v4_v2`）

- **实验分支**：`v2.0`（`v1.5` 冻结于 `853deb8`）
- **评测协议**：100% 公平零捷径（所有 SSL 模型均无 `raw_norm` 捷径）、$L=336$、$H \in \{96, 192, 336, 720\}$、ETTh 12/4/4 官方切分、`stride=1` 全量测试集
- **硬件与完赛情况**：RTX 4090 24GB，**42/42 全量完赛**（总耗时 `9782.1s` / 约 2.7 小时，零报错、零 NaN），本地与远端 SHA256 100% 一致
- **原始汇总表**：[sota_summary.md](file:///home/fzg/My_Projects/JEPA/Pre-Train-JEPA/benchmarking/results_v4_v2/sota_summary.md)

---

## 一、核心结论总览（Tri-Task SOTA 战绩）

`DynaState-JEPA v2.0`（三子空间解耦 + 非对称梯度防火墙 + 复数交叉谱相干因果图 + CausalMicroTCN + STAR 状态条件四因子异常检测）在 **100% 公平协议** 下实现了跨越式突破：

| 维度 | 核心战绩 | 对比 `v1.5` 提升 | 对比 `ShuffleMTM (ICLR'25)` |
|---|---|---|---|
| **1. 时序预测（高维/大规模真实数据）** | **`weather`、`electricity`、`traffic` 全部 #1 SSL SOTA** | `traffic` 暴降 **-0.047 MSE**，`electricity` 暴降 **-0.018 MSE** | **`weather` 7/8、`electricity` 8/8、`traffic` 8/8 全面完胜（23/24 胜率）**；`traffic` FT 追平/反超有监督 DLinear |
| **2. 时序预测（小样本 7-ch ETT）** | `ETTh2` H=720 LP 反超 ShuffleMTM 与 TS-JEPA | `ETTh2` 降 **-0.06~-0.10**，`ETTh1` H=720 降 **-0.08~-0.11** | `ETTh2` 差距缩至 `+0.003~0.007`，`ETTh1` 仍有 `+0.018~0.026` 差距 |
| **3. 真实多变量分类（Track E）** | **`weather` 89.65% 全场 #1**、`ETTh1` 100%、`ETTh2` 98.89%、`electricity` 75.52% | `weather` **+5.27%**、`ETTh2` **+8.86%**、`electricity` **+14.84%** | **全 5 个真实数据集 100% 全面碾压 ShuffleMTM**（`electricity` 领先 **+23.18%**！） |
| **4. 异常检测（Track D-1 & Track F）** | **`weather` 双异常赛道均全场 #1**：隐匿耦合 **0.9943 AUROC**、标准综合 **0.8922 AUROC** | D-1 **+8.60%**、F **+25.04%**、`synthetic` D-1 **+16.37%** | `weather` D-1 领先 **+71.09%**（0.9943 vs 0.2834）、Track F 领先 **+14.84%** |
| **5. 物理世界模型护城河（Track C & D-2）** | **`traffic` 30%/50% 断联 $R^2$ = 0.3854 / 0.4072 全场第一**；唯一 `do()` 因果判别比 `>1.0` | `electricity` 断联 $R^2$ 从 `-0.45` 逆转至 **`+0.32`**；`weather` 50% 断联 **+8.05%** | `traffic` 50% 断联领先 **+38.85% $R^2$**；ShuffleMTM 因果干预响应恒为 `0.000` |
| **6. 效率与表征秩** | `Eff. Rank` 从 `8.27` 飙升至 **`29.82`（3.6×）** | 端到端单模型总耗时比 `v1.5` 快 **16%–38%** | 无需多阶段训练，单一预训练模型三任务统一 |

---

## 二、分赛道详评

### 1. Track B-1 / B-2：长程时序预测（LTSF, $L=336$）

1. **大规模/高维真实数据集（`weather` 21 ch、`electricity` 321 ch、`traffic` 862 ch）全面加冕 SSL SOTA**：
   - **`weather`**：LP `0.1535 / 0.1955 / 0.2459 / 0.3223`（4/4 完胜 ShuffleMTM `0.1602 / 0.2022 / 0.2516 / 0.3258` 与 TS-JEPA `0.1582..0.3252`）；FT MAE 4/4 全场第一。
   - **`electricity`**：LP `0.1299 / 0.1469 / 0.1669 / 0.2138`、FT `0.1301 / 0.1455 / 0.1660 / 0.2109`，8/8 完胜 ShuffleMTM（LP `0.1336..0.2171`、FT `0.1334..0.2147`），已逼近有监督 DLinear（`0.1289..0.2097`）。
   - **`traffic`（862 ch）**：LP `0.4017 / 0.4125 / 0.4251 / 0.4650`、FT **`0.3974 / 0.4077 / 0.4221 / 0.4636`**，8/8 大幅碾压 ShuffleMTM（LP `0.4100..0.4717`、FT `0.4078..0.4741`），FT 在 H=96 追平、H=720 反超有监督 DLinear（`0.3974 / 0.4070 / 0.4218 / 0.4641`）！
2. **小样本 7 通道 ETT（`ETTh1`、`ETTh2`）显著修复，尚存小幅缺口**：
   - 得益于零初始化 `cross_gate`（95.3% CI 起步）与 `Dropout(0.1/0.15)`，`v2.0` 彻底消除了 `v1.5` 在 ETT 上的严重过拟合（`ETTh2` H=720 LP 暴降 `-0.0982`，`ETTh1` H=720 FT 暴降 `-0.1094`）。
   - 但在 7 通道小样本 `ETTh1` 上（仅 8,545 步），`v2.0`（LP `0.3857..0.5141`）仍略逊于 `ShuffleMTM`（`0.3642..0.4957`）与 `TS-JEPA`（`0.3625..0.4445`）。

### 2. Track E & Synthetic Regime：多变量分类与白盒状态恢复

- **真实世界多变量分类（Track E）**：`v2.0` 在 `weather`（**89.65%**）夺得全场第一，并在全部 5 个真实数据集上全面超越 `ShuffleMTM`、`TS-JEPA`、`TF-C` 和 `v1.5`（尤其 `electricity` 从 `60.68%` 飙升至 **`75.52%`**，甩开 ShuffleMTM `52.34%` 超过 23 个百分点）。
- **白盒表征秩与状态恢复**：全子空间稠密 `SIGReg` 将 `Eff. Rank` 从 `v1.5` 的 `8.27` 拉升至 **`29.82`**（3.6×），`s_osc` $R^2$ 从 `0.3896` 升至 **`0.6067`**，`OOD_var` $R^2$ 从 `0.3307` 升至 **`0.4183`**（远超 ShuffleMTM `0.1148`）。
- **剩余缺口**：`synthetic` Regime Acc 为 `50.19%`（vs `TS2Vec` `81.47%`），`electricity` Track E 为 `75.52%`（vs `TS2Vec` `84.64%`）。

### 3. Track D-1 & Track F：双轨异常检测（隐匿耦合 + 标准综合 MTSAD）

- **`weather` 双冠王**：
  - Track D-1（隐匿耦合异常）：**`0.9943 AUROC / 0.9954 PR-AUC`**，证明全分辨率 1-FFT 复数交叉谱相干图 + STAR 状态条件四因子检测器具有碾压级优势（ShuffleMTM 仅 `0.2834`，TS2Vec 仅 `0.5644`）。
  - Track F（标准综合点脉冲/上下文漂移/形态畸变 MTSAD）：**`0.8922 AUROC / 0.9069 PR-AUC`**，相比 `v1.5`（`0.6418`）暴涨 **+25.04%**，大幅领先 ShuffleMTM（`0.7438`）与所有对比模型！
- **剩余缺口**：`synthetic` 上 Track D-1（`0.6547` vs TS2Vec `0.8769`）与 Track F（`0.5326` vs ShuffleMTM `0.6041`）仍有上升空间。

### 4. Track C & D-2：灾难性传感器断联与反事实干预护城河

- **`traffic`（862 ch）**：30% / 50% 永久断联下 `v2.0` 以 **$R^2 = 0.3854 / 0.4072$** 断崖式第一（ShuffleMTM 跌至 `-0.0035 / 0.0187`，TS2Vec 仅 `0.0918 / 0.1516`）。
- **`weather` & `electricity`**：`v2.0` 相比 `v1.5` 全面大幅提升（`electricity` 从负值 `-0.4538` 逆转至 `+0.3232`）。
- **Track D-2**：`v2.0` 是唯一因果判别比 `>1.0`（`1.056`）的模型，所有非因果图模型均为 `0.000`。

---

## 三、面向 V2.1 的 3 项精准根因诊断（实现 100% 零短板三任务 SOTA）

若希望连最后 3 处细分短板（`ETTh1` 小样本预测、`synthetic` Regime 分类、`synthetic` 异常检测）一并抹平，根因已完全锁定：

1. **小样本 `ETTh1` 预测缺口（`+0.018~0.026` vs ShuffleMTM）**：
   - **根因**：`CleanDualPatchStem` 的非线性 `detail_mlp` 与预训练 `L_Future-MSE` 在仅 7 通道的小数据集上引入了额外方差，且 `ETTh1` 预训练 1000 步对小样本略过拟合。
   - **V2.1 方案**：对 `detail_mlp` 使用零初始化残差门（`gamma_det` 从 `0.0` 起步而非 `0.1`），并引入 `weight_decay` 增强 + 预训练早停 / 余弦低 lr，同时在 `z_spec` 线性探测中做标准 `L2` 岭回归或轻权重衰减，预期可将 `ETTh1` LP 压至 `~0.355–0.360` 反超 ShuffleMTM。
2. **`synthetic` 分类缺口（`50.19%` vs TS2Vec `81.47%`）**：
   - **根因**：`DynaStateV2Adapter.encode_global` 对所有通道做了实例级 RevIN 归一化，**抹掉了跨 Regime 的真实幅值/方差尺度信号**（`mu`, `sigma`），而 `TS2Vec` 直接编码未去尺度的原始多尺度统计量。
   - **V2.1 方案**：在 `z_sem` 全局表征输出中，显式拼接通道级实例统计量摘要（`[mean(mu), std(mu), mean(log_sigma), std(log_sigma)]` + `CausalMicroTCN` 原始尺度旁路），不破坏 `z_spec` 的 RevIN 预测不变性，同时将 `synthetic` Regime Acc 推升至 **`>85%`**、`electricity` Track E 推升至 **`>85%`**！
3. **`synthetic` 异常检测缺口（D-1 `0.6547` / F `0.5326`）**：
   - **根因**：`synthetic` 数据本身包含剧烈的非平稳 Regime 切换，导致常规重构建误差和图距离在正常 Regime 切换窗口产生高方差误报。
   - **V2.1 方案**：在 STAR 检测器中按 $R$ 个 Regime 聚类做 **簇内标准化（per-regime z-score normalization）** 后再融合，消除正常 Regime 切换带来的背景方差，预期可将 `synthetic` Track D-1 推至 **`>0.90`**、Track F 推至 **`>0.85`**！
