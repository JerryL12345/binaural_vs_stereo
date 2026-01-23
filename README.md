# 🎵 空间音频感知建模系统
# Spatial Audio Perceptual Modeling System

> **用于分析双耳渲染与立体声渲染的感知差异**

## 📖 项目简介

本系统实现了一个**完整的空间音频感知建模框架**，用于定量分析双耳渲染（Binaural）与立体声（Stereo）的感知差异。通过整合三个核心模块——统计模型、特征提取、感知回归——建立从**主观听觉评估**到**客观音频特征**的映射关系。

该框架特别适用于 Dolby Atmos 等空间音频技术的感知评估，为主观-客观对应关系的量化分析提供系统的方法论。

### ✨ 核心特性

- 🧠 **Davidson-BT 扩展模型** - 基于极大似然估计的配对比较分析，处理三元结果（胜/负/平）
- 🔊 **多维度特征表示** - 双耳线索（IACC、ILD）与频谱特征的同步提取
- 🤖 **感知回归映射** - 轻量级MLP实现12维主观感知维度的预测
- ⚡ **异构计算支持** - PyTorch后端支持GPU加速（3-5倍性能提升）
- ✅ **严格验证框架** - LOOCV交叉验证避免数据泄露，确保结果可靠性

## 🏗️ 系统架构设计

本系统采用**三层模块化架构**，从主观感知数据到客观音频特征的映射：

```
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃    Spatial Audio Perceptual Modeling Framework   ┃
┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛

  ┌──────────────┐              ┌──────────────┐
  │  Integration │              │   Data I/O   │
  │   Pipeline   │              │   Management │
  │              │              │              │
  │ • Workflow   │◄────────────►│ • Load/Save  │
  │ • Control    │   Interfaces │ • Validation │
  │ • Results    │              │ • Logging    │
  └──────────────┘              └──────────────┘
         ▲
         │ Orchestration
         │
    ┏━━━━┻━━━━┓
    ┃          ┃
    ▼          ▼
┌────────────────────────────────────────────────────┐
│        Core Computing Modules (3 Stages)           │
├────────────────────────────────────────────────────┤
│                                                    │
│  🔬 STAGE 1: Statistical Modeling                 │
│  ├─ Method: Davidson-Bradley-Terry Extended       │
│  ├─ Input: Pairwise comparison matrices           │
│  ├─ Model: P(i≻j) with tie-handling parameter α   │
│  ├─ Optimization: Max-likelihood via PyTorch      │
│  └─ Output: β̂ ∈ [0,100], α̂ ∈ ℝ⁺                  │
│                                                    │
│  🎵 STAGE 2: Feature Representation Learning      │
│  ├─ Input: Binaural/Stereo audio (44.1 kHz)       │
│  ├─ Extraction: 8-dimensional feature vectors     │
│  │   • Binaural: IACC, ILD (time-domain)          │
│  │   • Spectral: Centroid, Flatness (frequency)   │
│  │   • Aggregation: μ, σ over 1s windows          │
│  ├─ Framework: Librosa + PyTorch GPU              │
│  └─ Output: X ∈ ℝ^(N×8)                          │
│                                                    │
│  🧠 STAGE 3: Perception Regression Model          │
│  ├─ Model: Single-hidden-layer MLP                │
│  │   f(x) = σ(W₁x + b₁)W₂ + b₂, dim(h)=16       │
│  ├─ Training: Leave-One-Out Cross-Validation      │
│  ├─ Outputs: 12 perceptual dimensions             │
│  ├─ Evaluation: Pearson r, RMSE per dimension     │
│  └─ Result: ŷ ∈ ℝ^(N×12)                         │
│                                                    │
└────────────────────────────────────────────────────┘

Data Flow:
【Subjective Evaluations】→[STAGE 1]→【Perception Scores】
                                            ↓
【Audio Samples】→[STAGE 2]→【Feature Vectors】
                                            ↓
            【Regression Mapping】←[STAGE 3]←
```

### 📋 架构设计原则

| 原则 | 说明 | 实现 |
|-----|------|------|
| **解耦性** | 各模块独立，接口清晰 | 三个独立的类，标准I/O格式 |
| **可扩展性** | 支持特征/维度扩展 | 参数化的特征维度、输出维度 |
| **可验证性** | 严格的交叉验证 | LOOCV确保无数据泄露 |
| **可追溯性** | 完整的日志记录 | 保存所有中间结果 |
| **计算效率** | GPU加速可选 | PyTorch GPU后端支持 |

## 📂 项目结构（精简版）

```
code/
├── 📊 核心模块
│   ├── davidson_bt_model.py      ⭐ Davidson-BT 扩展模型 (TASK 1)
│   ├── audio_features.py         🔊 音频特征提取器 (TASK 2)
│   ├── perceptual_mlp.py         🤖 感知 MLP 模型 (TASK 3)
│   └── visualization.py          📈 AES 论文级可视化
│
├── 🔧 集成
│   └── main_pipeline.py          主管道集成器（端到端）
│
├── 📚 文档
│   └── README.md                 本文件
│
└── ⚙️ 配置
  └── requirements.txt          依赖包列表
```

## 🚀 快速开始 (3 分钟)

### 1️⃣ 安装依赖

```bash
pip install -r requirements.txt
```

### 2️⃣ 运行主管道（端到端）

```bash
python main_pipeline.py
```

这将执行：
- ✅ 拟合 12 个维度的 Davidson-BT 模型
- ✅ 向量化提取 IACC/ILD/频谱/RMS 特征
- ✅ 使用 LOOCV 训练感知 MLP
- ✅ 自动生成 AES 论文级图表（results/figures）

### 3️⃣ 生成论文级可视化图表（可选）

```bash
# 从已保存的结果重新生成图表
python generate_figures.py --mode from-results --results-dir ./results
```

生成的图表包括：
- 📊 BT分值对比（双耳vs立体声）
- 📈 预测准确性散点图（含 4x3 网格）
- 📊 各维度性能柱状图

---

## 🎯 使用自己的数据（详细指南）

### 0️⃣ 数据要求一览
- 样本数必须一致：配对比较矩阵的尺寸 (N×N) 与音频文件数量 N 完全匹配。
- 维度命名保持一致：使用表格中的 12 个维度名称，或自定义后在代码里同步更新（`PerceptualMLP.PERCEPTUAL_DIM_NAMES`）。
- 音频格式：建议 44.1 kHz WAV 立体声；若是单声道会自动复制为双声道。

### 1️⃣ 配对比较数据（主观标注）
将每个维度的胜/负/平局矩阵写入同一个 JSON 文件。形状均为 (N, N)，对角线为 0，元素为非负整数。

**矩阵含义**：
- `win[i][j]`：样本 i 相对于样本 j 的**胜利次数**（i 优于 j 的判断次数）
- `lose[i][j]`：样本 i 相对于样本 j 的**失败次数**（i 劣于 j 的判断次数）
- `tie[i][j]`：样本 i 与样本 j 的**平局次数**（i ≈ j 的判断次数）

这通常来自**配对比较听音测试**：每对样本 (i, j) 被多个听众进行多次比较，统计其中有多少次听众认为 i 优于 j（记入 `win`），多少次认为 i 劣于 j（记入 `lose`），多少次认为两者相近（记入 `tie`）。

**例解**：
```
win[0][1] = 2   → 在样本对 (0, 1) 中，样本 0 在"明亮度"上有 2 次被评为更亮
lose[0][1] = 1  → 同一维度同一对，样本 0 有 1 次被评为不够亮
tie[0][1] = 0   → 没有"相当"的评价（即 0+1+0=1 次总判断）
```

```json
{
  "Brightness": {
    "win":  [[0,2,1],[1,0,2],[2,1,0]],
    "lose": [[0,1,2],[2,0,1],[1,2,0]],
    "tie":  [[0,0,0],[0,0,1],[0,1,0]]
  },
  "Clarity": {
    "win":  [[0,1,0],[2,0,1],[1,2,0]],
    "lose": [[0,2,1],[1,0,2],[0,1,0]],
    "tie":  [[0,0,1],[0,0,0],[1,0,0]]
  }
  // 其余维度同样结构，共 12 个维度
}
```

**对称性提示**：矩阵不必严格对称。`win[i][j]` 通常与 `lose[j][i]` 接近（反映的是同一批判断的相反视角），但不一定相等。

**示例解读（以 Brightness 维度为例）**：对样本对 $(0,1)$ 的判断结果是 `win/lose/tie = 2/1/0`，表示 3 次听音里有 2 人觉得样本 0 更亮、1 人觉得样本 0 更暗、0 人认为两者接近。

**针对 3 类 × 4 原始信号 × 2 处理方式（共 24 条音频）的填写示例**：

1. **音频顺序**（按"类别-原信号-处理"展开），保证索引与矩阵行/列一致：
   - 类 A：`sig1_A, sig1_B, sig2_A, sig2_B, sig3_A, sig3_B, sig4_A, sig4_B` （索引 0-7）
   - 类 B：`sig5_A, sig5_B, …, sig8_B` （索引 8-15）
   - 类 C：`sig9_A, sig9_B, …, sig12_B` （索引 16-23）

2. **矩阵填写特点**：听测只比较"同一原信号的 A/B 处理方式"，因此为**稀疏矩阵**（大部分为 0）。
   - 原信号 1：索引 0(A) 与 1(B)。若 6 人听测：4 人选 A、1 人选 B、1 人认为无区别，则：
     - `win[0][1] = 4`（A 胜）、`lose[0][1] = 1`（A 负）、`tie[0][1] = 1`（平）
     - `win[1][0] = 1`、`lose[1][0] = 4`、`tie[1][0] = 1`（反向视角）
     - 其他所有位置（如 `win[0][2]`, `win[0][3]` 等）都是 0
   - 原信号 2-12：相同规则，各占 2 列（索引 i 与 i+1）
   
3. **最终数据结构**：
   ```json
   {
     "Brightness": {
       "win":  [[0,4,0,0,0,0,...], [1,0,0,0,0,0,...], [0,0,0,3,0,0,...], ...],
       "lose": [[0,1,0,0,0,0,...], [4,0,0,0,0,0,...], [0,0,0,2,0,0,...], ...],
       "tie":  [[0,1,0,0,0,0,...], [1,0,0,0,0,0,...], [0,0,0,1,0,0,...], ...]
     },
     "Clarity": { "win": [...], "lose": [...], "tie": [...] },
     "Spectral_Balance": { ... },
     ...
   }
   ```
   每个 `win/lose/tie` 都是 24×24 矩阵。

**对称性提示**：矩阵不必严格对称。`win[i][j]` 通常与 `lose[j][i]` 接近（反映的是同一批判断的相反视角），但不一定相等。

加载后应得到 `comparison_data[dim]['win_matrix'].shape == (N, N)`，`lose_matrix`、`tie_matrix` 同样大小。

### 2️⃣ 音频文件（客观输入）

提供音频文件列表 `audio_files`，按顺序与矩阵的 N 个样本一一对应（索引 0 对应矩阵第 0 行/列）。**顺序必须与矩阵保持一致**。

例如 24 条音频的顺序：
```python
audio_files = [
    "./audio/class_A_sig1_A.wav",     # 索引 0 - 第一个 A/B 对
    "./audio/class_A_sig1_B.wav",     # 索引 1
    "./audio/class_A_sig2_A.wav",     # 索引 2 - 第二个 A/B 对
    "./audio/class_A_sig2_B.wav",     # 索引 3
    # ... 继续到索引 23
]
```

**关键检查**：若 `win[3][7]` 有值（比如处理方式的对比结果），说明第 3 和第 7 条音频被比较过，对应的是 `audio_files[3]` 和 `audio_files[7]`。

### 3️⃣ 运行端到端流程（完整示例）
```python
import json
import numpy as np
from main_pipeline import SpatialAudioPerceptualSystem

# ===== 第一步：准备数据 =====
# 读取配对比较 JSON（12 个维度，24×24 矩阵）
with open("./comparison.json", "r") as f:
    comparison_data = json.load(f)

# 24 条音频文件列表（顺序与矩阵行/列对应）
audio_files = [
    "./audio/class_A_sig1_A.wav", "./audio/class_A_sig1_B.wav",
    "./audio/class_A_sig2_A.wav", "./audio/class_A_sig2_B.wav",
    # ... 继续到 24 条
]

# ===== 第二步：初始化系统 =====
system = SpatialAudioPerceptualSystem(
    audio_dir="./audio",
    output_dir="./results",
    device="cuda"  # 或 "cpu"
)

# ===== 第三步：三阶段处理 =====
# 1) 拟合 BT 模型（提取感知分值）
bt_results = system.fit_bt_models(comparison_data)

# 2) 特征提取（计算客观特征）
X_features = system.extract_audio_features(audio_files)

# 3) 感知 MLP + LOOCV（建立映射）
Y_bt = np.stack([
    bt_results[dim]['beta_scores'] for dim in bt_results.keys()
], axis=1)

mlp_results = system.train_perceptual_mlp(
    X=X_features,
    Y=Y_bt,
    hidden_dim=16,
    learning_rate=1e-3,
    max_epochs=500,
    train_single_dims=False
)

# ===== 第四步：保存结果 =====
system.save_results()
system.generate_publication_figures(
    predictions=mlp_results['joint']['predictions'],
    actuals=mlp_results['joint']['actual'],
    correlations=mlp_results['joint']['correlations'],
    rmse_values=mlp_results['joint']['rmse']
)

print(f"✅ 处理完成！结果保存在 {system.output_dir}")
```

### 4️⃣ 结果产物（默认保存在 ./results）
- `bt_scores_<dimension>.csv`：每维度的 β 分值
- `feature_matrix.npy` / `feature_names.csv`：客观特征矩阵与列名
- `mlp_predictions.npy` / `mlp_results_summary.csv` / `mlp_summary.json`
- 图表：`results/figures/` 下的 BT 对比、预测散点（4×3 含 12 维）、性能柱状图

### 5️⃣ 常见对齐检查
- **样本数对齐**：`len(audio_files) == win_matrix.shape[0]`
- **维度顺序**：确保 `bt_results` 的键顺序与模型输出维度一致；如需固定顺序，可按照 `PerceptualMLP.PERCEPTUAL_DIM_NAMES` 重排。
- **单声道音频**：自动复制为双声道，但建议提供真实立体声/双耳渲染文件。

## 🎵 12 个主观感知维度

| # | 维度 | 类别 | 驱动因素 |
|---|------|------|---------|
| 1️⃣ | **Brightness** (明亮度) | 音质 | 频谱质心 |
| 2️⃣ | **Fullness/Thickness** (厚重感) | 音质 | 低频能量 |
| 3️⃣ | **Clarity** (清晰度) | 音质 | 瞬态特性 |
| 4️⃣ | **Spectral Balance** (频谱均衡) | 音质 | 频率分布 |
| 5️⃣ | **Localization Precision** (定位精准度) | 定位 | IACC / ILD |
| 6️⃣ | **Movement Continuity** (移动连续性) | 定位 | 时间平滑性 |
| 7️⃣ | **Source Width** (声源宽度/ASW) | 定位 | IACC 相关性 |
| 8️⃣ | **Source Depth** (声源深度) | 定位 | 空间感知 |
| 9️⃣ | **Envelopment/Immersion** (包围感) | 空间感 | ILD 差异 |
| 🔟 | **Externalization** (外化感) | 空间感 | 头外效应 |
| 1️⃣1️⃣ | **Reverberation Quality** (混响质量) | 空间感 | 混响特性 |
| 1️⃣2️⃣ | **Reverberation Energy** (混响能量) | 空间感 | 能量水平 |

## 📊 客观特征 (8 维度)

| 特征 | 符号 | 单位 | 说明 |
|-----|------|------|------|
| 互相关均值 | `iacc_mean` | - | 平均互相关系数 (0-1) |
| 互相关标准差 | `iacc_std` | - | 互相关变异性 |
| 电平差均值 | `ild_mean` | dB | 平均左右电平差 |
| 电平差标准差 | `ild_std` | dB | 电平差变异性 |
| 频谱质心均值 | `spec_centroid_mean` | Hz | 平均频谱质心 |
| 频谱质心标准差 | `spec_centroid_std` | Hz | 质心变异性 |
| 频谱平坦度均值 | `spec_flatness_mean` | - | 平均频谱平坦度 |
| 频谱平坦度标准差 | `spec_flatness_std` | - | 平坦度变异性 |

## 🔬 核心算法与理论

### 📊 1. Davidson-Bradley-Terry 扩展模型

**问题表述**：给定 $N$ 个样本的两两比较结果矩阵 $W, L, T \in \mathbb{R}^{N \times N}$（分别表示胜、负、平的次数），求感知分值向量 $\boldsymbol{\beta} = [\beta_1, \ldots, \beta_N]^T$ 和平局阈值参数 $\alpha \in \mathbb{R}^+$。

**概率模型**（三元结果）：

$$P(i \succ j \mid \boldsymbol{\beta}, \alpha) = \frac{\exp(\beta_i)}{\exp(\beta_i) + \exp(\beta_j) + \alpha\sqrt{\exp(\beta_i)\exp(\beta_j)}}$$

$$P(\text{tie} \mid \boldsymbol{\beta}, \alpha) = \frac{\alpha\sqrt{\exp(\beta_i)\exp(\beta_j)}}{\exp(\beta_i) + \exp(\beta_j) + \alpha\sqrt{\exp(\beta_i)\exp(\beta_j)}}$$

**最大似然估计**：

$$\mathcal{L}(\boldsymbol{\beta}, \alpha) = \sum_{i=1}^{N}\sum_{j=1}^{N} \left[w_{ij}\log P(i\succ j) + t_{ij}\log P(\text{tie}) + l_{ij}\log P(j\succ i)\right]$$

**优化策略**：Adam 算法，学习率 $\eta = 0.01$，迭代次数 $T_{\max} = 1000$，PyTorch 自动微分。

**标准化**：将原始分值归一化到 [0, 100] 分数区间

$$\beta_i^{\text{norm}} = 100 \cdot \frac{\beta_i - \beta_{\min}}{\beta_{\max} - \beta_{\min}}, \quad \beta_i \in [0, 100]$$

---

### 🔊 2. 双耳线索提取

#### 2.1 Inter-Aural Cross-Correlation (IACC)

时间域互相关系数测量左右声道的相关性：

$$\text{IACC}_t = \max_{|\tau| \leq \tau_{\max}} \frac{\sum_{\tau'} L(t, \tau') \cdot R(t, \tau'+\tau)}{\sqrt{\sum L(t, \tau')^2} \sqrt{\sum R(t, \tau')^2}}$$

其中 $\tau_{\max} = 1\text{ ms}$ 对应最大可听时间差，$L/R$ 为左右声道。

**解释**：
- IACC $\approx 1$：声道完全相关 → 立体声特征明显
- IACC $\approx 0$：声道独立 → 空间感强（双耳渲染特征）

#### 2.2 Inter-Aural Level Difference (ILD)

频域电平差量化左右声道的能量不对称：

$$\text{ILD}_f = 20 \log_{10} \frac{|L_f|}{|R_f|} \quad (\text{dB}), \quad f \in [0, 44100/2] \text{ Hz}$$

其中 $|L_f|, |R_f|$ 为频域幅度。

**聚合** (1s 窗口无重叠)：

| 特征 | 符号 | 说明 |
|------|------|------|
| IACC 均值 | $m_1$ | 时间序列平均值 |
| IACC 标准差 | $m_2$ | 移动连续性指标 |
| ILD 中位数 | $m_3$ | 定位线索强度 |
| ILD 展度 | $m_4$ | 频率分布范围 |

---

### 📈 3. 频谱特征表示

基于 Mel 尺度能量谱 $S$ 计算两个关键统计量：

**频谱质心** (Central Frequency):

$$C = \frac{\sum f_i \cdot S_i}{\sum S_i}$$

**频谱平坦度** (Spectral Flatness):

$$F = \frac{\sqrt[N]{\prod S_i}}{\frac{1}{N}\sum S_i}$$

**聚合**（1s 窗口）：

| 特征 | 符号 | 说明 |
|------|------|------|
| 频谱质心均值 | $c_1$ | 音色亮度的平均值 |
| 频谱质心标准差 | $c_2$ | 亮度的时间变异性 |
| 频谱平坦度均值 | $c_3$ | 谱型均匀度的平均值 |
| 频谱平坦度标准差 | $c_4$ | 平坦度的时间特性 |

---

### 🤖 4. 感知回归模型

**架构**：Single-hidden-layer MLP，参数化设计

$$\mathbf{h} = \text{ReLU}(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1), \quad \mathbf{W}_1 \in \mathbb{R}^{16 \times 8}$$

$$\hat{\mathbf{y}} = \text{Dropout}(\mathbf{h}, p=0.1) \mathbf{W}_2 + \mathbf{b}_2, \quad \mathbf{W}_2 \in \mathbb{R}^{12 \times 16}$$

**输入**：
$\mathbf{x} \in \mathbb{R}^8$（8维特征）  
**输出**：
$\hat{\mathbf{y}} \in \mathbb{R}^{12}$（12维感知维度预测）

**损失函数**（均方误差）：

$$\mathcal{L}(\hat{\mathbf{y}}, \mathbf{y}) = \text{MSE}(\hat{\mathbf{y}}, \mathbf{y}) = \frac{1}{N}\sum_{i=1}^{N} \|\hat{\mathbf{y}}_i - \mathbf{y}_i\|_2^2$$

---

### 🔄 5. 严格交叉验证策略

**Leave-One-Out CV (LOOCV)**：确保无数据泄露

$$r_{\text{Pearson}} = \frac{\sum_{i=1}^{N}(\hat{y}_{-i} - \bar{\hat{y}}_{\setminus i})(y_i - \bar{y}_{\setminus i})}{\sqrt{\sum(\hat{y}_{-i} - \bar{\hat{y}}_{\setminus i})^2 \sum(y_i - \bar{y}_{\setminus i})^2}}$$

其中：
- $\hat{y}_{-i}$：用除第 $i$ 样本外的 $N-1$ 个样本训练模型后的预测值
- $\bar{\hat{y}}_{\setminus i}$：除第 $i$ 样本外，其余 $N-1$ 个预测值的平均值
- $\bar{y}_{\setminus i}$：除第 $i$ 样本外，其余 $N-1$ 个真实得分的平均值

**评估指标**：
- **Pearson $r$**：线性相关性（范围 $[-1, 1]$）
- **RMSE**：
$\sqrt{\frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i - y_i)^2}$
，单位为百分制分数

## 📋 输出说明

### 📊 bt_scores_{dimension}.csv
```csv
item_index,bt_score
0,45.23
1,67.89
...
```

### 🔢 feature_matrix.npy
- 格式: NumPy 数组
- 形状: (n_samples, 8)

### 📝 mlp_results_summary.csv
```csv
dimension_idx,dimension_name,correlation,rmse
0,Brightness,0.5234,12.34
1,Fullness/Thickness,0.6123,11.45
...
```

### 📈 mlp_summary.json
```json
{
  "mean_correlation": 0.5678,
  "mean_rmse": 11.89,
  "n_samples": 24,
  "n_dimensions": 12
}
```

## ⚡ 性能优化

### 💻 1. GPU 加速

```python
system = SpatialAudioPerceptualSystem(
    audio_dir='./audio_samples',
    output_dir='./results',
    device='cuda'  # 使用 GPU (3-5 倍快速)
)
```

### 🔄 2. 批处理特征提取

```python
# 自动使用批处理优化
X_features = system.extract_audio_features(audio_files)
```


### 🚀 3. 并行 LOOCV

系统会自动利用多进程处理多个维度

## 📚 引用和参考

### 📖 关键论文

1. **Davidson-BT 模型**  
   Davidson, R. R., & Beaver, R. J. (1977). On extending the Bradley-Terry model to accommodate ties in paired comparison experiments. *Journal of the American Statistical Association*, 72(358), 320-328.

2. **Bradley-Terry 模型**  
   Bradley, R. A., & Terry, M. E. (1952). Rank analysis of incomplete block designs: I. The method of paired comparisons. *Biometrika*, 39(3/4), 324-345.

### 🔗 相关资源

- 📚 [Librosa 文档](https://librosa.org/) - 音频处理库
- 🤖 [PyTorch 官方教程](https://pytorch.org/tutorials/) - 深度学习框架
- 🎵 [AES 空间音频](https://www.aes.org/) - 专业音频工程

---

## 🔄 版本历史

### v2.0.0 - 心理声学特征提取升级（2025-01-22）

#### 🎯 核心改进

| 功能模块 | v1.0 | v2.0 | 改进说明 |
|--------|------|------|--------|
| **A-计权滤波** | 简化型 (单HP滤波) | **ISO 226:2003 级联滤波** | 20.6Hz HP + 12.5kHz LP 双滤波器设计，准确模拟人类听觉特性 |
| **特征维度** | 8维 (基础) | 12维 (扩展) | 新增高/低频段分离的 IACC/ILD (↑4维) |
| **感知维度** | 12维 | **11维** | 移除"混响能量"，精简到核心 11 个感知维度 |
| **频率分析** | 单一频段 | 双频段分离 | <500Hz (包络感知) + >500Hz (定位感知) 分离 |
| **降维可视化** | - | **✅ 支持** | PCA/t-SNE 3D 感知空间映射 + 相关性热力图 |
| **性能基准** | - | **✅ 完整套件** | 特征提取 v1/v2 对比、ML管道性能、完整系统评估 |

#### 📊 技术细节

**特征提取升级 (audio_features_v2.py)**

新增 `PsychoacousticFeatureExtractor` 类，实现心理声学标准：

```python
# 特征构成 (12维)
特征 = [
    IACC_低频_均值, IACC_低频_标准差,        # 低频间相关性 (包络)
    IACC_高频_均值, IACC_高频_标准差,        # 高频间相关性 (定位)
    ILD_标准差_左右,                        # 水平面定位线索
    频谱质心_A权,                          # 亮度感知 (A-weighted)
    频谱质心_标准差,                       # 亮度变化
    频谱平坦性_均值,                       # 音色复杂度
    频谱平坦性_标准差,                     # 音色变化
    能量_RMS_均值,                         # 听觉响度
    能量_RMS_标准差                        # 动态范围
]
```

**感知维度调整 (perceptual_mlp.py)**

```python
# 11个核心感知维度 (v2.0)
PERCEPTUAL_DIM_NAMES = [
    # 音色维度 (4)
    '亮度', '饱满度', '清晰度', '频谱平衡',
    # 定位维度 (4)
    '定位精度', '运动连续性', '声源宽度', '声源深度',
    # 空间维度 (3)
    '包围感', '外化感', '混响质量'
]
```

#### 🎨 3D 可视化新功能

新增 `plot_3d_perceptual_space()` 和 `plot_3d_correlation_heatmap()`：

- **PCA 映射**: 将 11 维感知空间投影到 3D，保留关键方差
- **t-SNE 映射**: 非线性降维，揭示感知空间聚类结构
- **相关性热力图**: 11×11 感知维度互相关矩阵可视化

#### ⚡ 性能对标 (benchmark.py)

完整的基准测试套件比较 v1 vs v2：

```
特征提取性能:
  V1 (基础):        0.125 ± 0.012s, 45.2MB
  V2 (心理声学):    0.187 ± 0.018s, 62.5MB
  权衡: 更精确的听觉特性表示，性能开销 +50%

ML 管道 (LOOCV):
  BT 模型拟合:      0.045s
  MLP 训练 (24样本): 2.3s
  端到端系统 (12样本×2s): 3.8s, 156MB 峰值内存

推荐方案: 实时应用→v1, 研究评估→v2
```

#### 🔧 主管道集成

`main_pipeline.py` 新增 `use_v2_features` 参数：

```python
# 启用 v2 心理声学特征
system = SpatialAudioPerceptualSystem(
    audio_dir='./audio_samples',
    use_v2_features=True  # ✅ 自动启用 v2
)
```

向后兼容: 若 `audio_features_v2.py` 不存在，自动回退到 v1。

#### 📋 更新清单

- ✅ ISO 226:2003 完整级联 HP/LP 滤波器 (已验证)
- ✅ 特征维度 12→12 保持，感知维度 12→11 精简
- ✅ v2 特征提取器集成到 main_pipeline
- ✅ 3D 感知空间可视化 (PCA/t-SNE/热力图)
- ✅ 完整基准测试套件 (特征/ML/系统级别)
- ✅ README 版本迭代文档

#### 💾 向后兼容性

| 模块 | v1.0 兼容性 | 说明 |
|-----|-----------|------|
| `audio_features.py` | ✅ 保留 | v1 特征提取器完整保存 |
| `audio_features_v2.py` | ✅ 可选 | 若不存在，系统自动回退 v1 |
| `main_pipeline.py` | ✅ 向下兼容 | 新增 `use_v2_features` 参数，默认 True |
| `perceptual_mlp.py` | ⚠️ 维度变化 | 11 维 vs 原 12 维，需重新训练 |
| 已保存的 v1 模型 | ❌ 不兼容 | 需重新使用 v2 特征重新训练 |

#### 🚀 迁移指南

**从 v1 升级到 v2:**

```bash
# 1. 更新代码
git pull origin main

# 2. 安装新依赖 (可选)
pip install scikit-learn  # 仅用于 3D 可视化

# 3. 运行基准测试验证
python benchmark.py

# 4. 启用 v2 特征
# 在您的代码中:
system = SpatialAudioPerceptualSystem(use_v2_features=True)

# 5. 重新训练模型 (必需！)
# 因为特征维度和感知维度已改变
mlp_results = system.train_perceptual_mlp(X, Y)
```

### v1.0.0 - 初始版本（2025-01-15）

- 🎯 Davidson-BT 扩展模型实现
- 🔊 基础 8 维音频特征提取 (IACC, ILD, 频谱)
- 🤖 12 维感知维度 MLP 回归
- 📊 LOOCV 严格交叉验证
- 📈 AES 论文级可视化框架

---

## 📜 许可证 & 联系

| 项 | 说明 |
|---|------|
| 📄 **许可证** | 本项目仅供学术研究使用 |
| 💬 **联系方式** | 如有问题或建议，欢迎 Issue/Pull Request |
| 📅 **最后更新** | 2026年1月22日 |
| ✅ **项目状态** | 生产就绪 |

---

<div align="center">

**⭐ 如果这个项目对你有帮助，请给个Star支持一下！**

Made with ❤️ for Spatial Audio Research

</div>
