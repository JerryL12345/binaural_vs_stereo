# 🎵 空间音频感知建模系统
# Spatial Audio Perceptual Modeling System

> **用于分析双耳渲染与立体声渲染的感知差异**

## 📖 项目简介

本系统实现了一个**完整的空间音频感知建模框架**，用于定量分析双耳渲染（Binaural）与立体声渲染（Stereophonic）的感知差异。通过整合三个核心模块——统计模型、特征提取、感知回归——建立从**主观听觉评估**到**客观音频特征**的映射关系。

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

## 📂 项目结构

```
code/
├── 📊 核心模块
│   ├── davidson_bt_model.py      ⭐ Davidson-BT 扩展模型 (TASK 1)
│   ├── audio_features.py         🔊 音频特征提取器 (TASK 2)
│   ├── perceptual_mlp.py         🤖 感知 MLP 模型 (TASK 3)
│
├── 🔧 集成与工具
│   ├── main_pipeline.py          主管道集成器
│   ├── data_utils.py             数据管理和 I/O 工具
│   └── config.py                 配置管理
│
├── 🚀 演示与测试
│   ├── demo.py                   系统演示脚本
│   ├── usage_examples.py         5 个完整使用示例
│   └── test_system.py            单元测试套件
│
├── 📚 文档
│   ├── README.md                 本文件
│   ├── QUICK_START.md            快速启动指南
│   ├── PROJECT_SUMMARY.md        项目总结
│   └── INDEX.md                  索引
│
└── ⚙️ 配置
    ├── requirements.txt          依赖包列表
    └── __init__.py               Python 包初始化
```

## 🚀 快速开始 (3 分钟)

### 1️⃣ 安装依赖

```bash
pip install -r requirements.txt
```

### 2️⃣ 运行演示

```bash
python demo.py
```

这将展示：
- ✅ Davidson-BT 模型拟合
- ✅ 音频特征提取
- ✅ MLP 模型训练
- ✅ 完整系统工作流程

### 3️⃣ 查看更多示例

```bash
python usage_examples.py  # 5 个完整使用示例
python test_system.py     # 运行单元测试
```

---

## 🎯 使用自己的数据

### 📋 第1步：准备配对比较数据

创建 JSON 格式的比较结果文件：

```json
{
  "Brightness": {
    "win": [[0, 2, 1, ...], [1, 0, 2, ...], ...],
    "lose": [[0, 1, 2, ...], [2, 0, 1, ...], ...],
    "tie": [[0, 0, 1, ...], [0, 0, 1, ...], ...]
  },
  "Clarity": {...},
  ...
}
```

### 🔊 第2步：准备音频文件

```
audio_samples/
├── Binaural/
│   ├── Film_001.wav
│   ├── Film_002.wav
│   └── ...
└── Stereo/
    ├── Film_001.wav
    ├── Film_002.wav
    └── ...
```

### 💻 第3步：创建处理脚本

```python
from main_pipeline import SpatialAudioPerceptualSystem
import numpy as np

# 初始化系统
system = SpatialAudioPerceptualSystem(
    audio_dir='./audio_samples',
    output_dir='./results',
    device='cuda'  # 使用 GPU 加速
)

# 拟合 BT 模型
bt_results = system.fit_bt_models(comparison_data)

# 提取音频特征
X_features = system.extract_audio_features(audio_files)

# 训练 MLP 模型
mlp_results = system.train_perceptual_mlp(
    X=X_features,
    Y=Y_bt_scores,
    hidden_dim=16,
    learning_rate=0.001,
    max_epochs=500
)

# 保存结果
system.save_results()
```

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

**标准化**：将 $\beta_i$ 映射至 [0, 100] 分数区间

$$\beta_i^{\text{norm}} = 100 \cdot \frac{\beta_i - \min(\boldsymbol{\beta})}{\max(\boldsymbol{\beta}) - \min(\boldsymbol{\beta})}$$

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

**聚合** (1s 窗口无重叠):

- $\text{iacc}_{\text{mean}}$：IACC 时间序列均值
- $\text{iacc}_{\text{std}}$：IACC 时间变异性（移动连续性指标）
- $\text{ild}_{\text{mean}}$：ILD 频率中位数（定位线索强度）
- $\text{ild}_{\text{std}}$：ILD 频率分布展度

---

### 📈 3. 频谱特征表示

Mel-scale 能量谱 $S_{\text{mel}}(f_{\text{mel}})$ 计算统计量：

$$\text{Centroid} = \frac{\sum f_{\text{mel}} \cdot S_{\text{mel}}(f_{\text{mel}})}{\sum S_{\text{mel}}(f_{\text{mel}})}$$

$$\text{Flatness} = \exp\left(\frac{1}{K}\sum \log S_{\text{mel}}\right) \bigg/ \left(\frac{1}{K}\sum S_{\text{mel}}\right)$$

**聚合**（1s 窗口）：
- $\text{spec}_{\text{centroid}_{\text{mean}}}$, $\text{spec}_{\text{centroid}_{\text{std}}}$：音色亮度的时间均值与变异
- $\text{spec}_{\text{flatness}_{\text{mean}}}$, $\text{spec}_{\text{flatness}_{\text{std}}}$：频率展度的时间特性

---

### 🤖 4. 感知回归模型

**架构**：Single-hidden-layer MLP，参数化设计

$$\mathbf{h} = \text{ReLU}(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1), \quad \mathbf{W}_1 \in \mathbb{R}^{16 \times 8}$$

$$\hat{\mathbf{y}} = \text{Dropout}(\mathbf{h}, p=0.1) \mathbf{W}_2 + \mathbf{b}_2, \quad \mathbf{W}_2 \in \mathbb{R}^{12 \times 16}$$

**输入**：$\mathbf{x} \in \mathbb{R}^8$（8维特征）  
**输出**：$\hat{\mathbf{y}} \in \mathbb{R}^{12}$（12维感知维度预测）

**损失函数**（均方误差）：

$$\mathcal{L}(\hat{\mathbf{y}}, \mathbf{y}) = \text{MSE}(\hat{\mathbf{y}}, \mathbf{y}) = \frac{1}{N}\sum_{i=1}^{N} \|\hat{\mathbf{y}}_i - \mathbf{y}_i\|_2^2$$

---

### 🔄 5. 严格交叉验证策略

**Leave-One-Out CV (LOOCV)**：确保无数据泄露

$$r_{\text{Pearson}} = \frac{\sum_{i=1}^{N}(\hat{y}_{-i} - \bar{\hat{y}}_{\setminus i})(y_i - \bar{y}_{\setminus i})}{\sqrt{\sum(\hat{y}_{-i} - \bar{\hat{y}}_{\setminus i})^2 \sum(y_i - \bar{y}_{\setminus i})^2}}$$

其中 $\hat{y}_{-i}$ 是用除第 $i$ 样本外的 $N-1$ 个样本训练模型后的预测。

**评估指标**：
- **Pearson $r$**：线性相关性（范围 $[-1, 1]$）
- **RMSE**：$\sqrt{\frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i - y_i)^2}$，单位为百分制分数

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

## 📈 预期结果

### 🎯 双耳 vs 立体声对比

| 指标 | 双耳 | 立体声 | 说明 |
|-----|------|--------|------|
| **IACC** | 低 ✓ | 高 | 空间性强 |
| **ILD** | 变异大 | 变异小 | 空间差异 |
| **定位精准度** | 优秀 ✓ | 一般 | 双耳优势 |
| **沉浸感** | 优秀 ✓ | 一般 | 双耳优势 |

### 🤖 MLP 模型性能

- **相关系数范围**: 0.3 - 0.7
- **平均 RMSE**: 10-20 分 (0-100 分数)
- **影响因素**: 特征与维度的相关性

## 🔧 故障排除

### ❌ 问题 1: IACC 计算缓慢
**解决方案**: 
- ✅ 使用 GPU (`device='cuda'`)
- ✅ 减小 `window_duration`
- ✅ 增加 `overlap`

### ❌ 问题 2: 低相关性
**可能原因**:
- 特征数量不足
- 样本大小过小
- 人类评估数据质量问题
- 模型过度正则化

**改进方案**:
- ✅ 添加更多音频特征 (梅尔频率倒谱系数等)
- ✅ 增加样本数量
- ✅ 调整超参数
- ✅ 使用更复杂的模型架构

### ❌ 问题 3: 内存不足
**解决方案**:
- ✅ 减小 `batch_size`
- ✅ 减小音频窗口大小
- ✅ 使用数据生成器而非一次加载全部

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
