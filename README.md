# 🎵 空间音频感知建模系统
# Spatial Audio Perceptual Modeling System

[![GitHub release](https://img.shields.io/badge/release-v3.2.0-blue.svg)](https://github.com/JerryL12345/binaural_vs_stereo/releases/tag/v3.2.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8+-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.10+-orange.svg)](https://pytorch.org/)
[![Web UI](https://img.shields.io/badge/UI-Flask%20Web-blue.svg)](#-web-ui-flask)

> **用于分析双耳渲染与立体声渲染的感知差异**
>
> 📦 **[下载最新版本 v3.2.0](https://github.com/JerryL12345/binaural_vs_stereo/releases/tag/v3.2.0)** | 📚 **[快速开始](QUICK_START_WEB_UI.md)** | 🔬 **[特征说明](FEATURES.md)** | 📝 **[发布说明](RELEASE_v3.0.0.md)**

## 📖 项目简介

本系统实现了一个**完整的空间音频感知建模框架**，用于定量分析双耳渲染（Binaural）与立体声（Stereo）的感知差异。通过整合三个核心模块——统计模型、特征提取、感知回归——建立从**主观听觉评估**到**客观音频特征**的映射关系。

该框架特别适用于 Dolby Atmos 等空间音频技术的感知评估，为主观-客观对应关系的量化分析提供系统的方法论。

### ✨ 核心特性

- 🧠 **Davidson-BT 扩展模型** - 基于极大似然估计的配对比较分析，处理三元结果（胜/负/平）
- 🔊 **63 维多层次特征** - 双耳线索、频带、频谱、心理声学特征的完整提取
- 🤖 **维度级 Attention MLP** - 每个主观维度独立学习63个特征的注意力权重（11×63权重矩阵）
- 📊 **维度级特征重要性** - 可视化每个维度的独立注意力权重，深入理解维度特异性
- ⚡ **异构计算支持** - PyTorch后端支持GPU加速（3-5倍性能提升）
- ✅ **严格验证框架** - LOOCV交叉验证避免数据泄露，确保结果可靠性

### 🆕 v3.2.0 新增特性

- 🎯 **维度级注意力机制** - 每个主观维度（11个）独立训练注意力权重，细粒度特征重要性分析
- 📊 **维度级可视化** - 11×63维度-特征热力图，展示每个维度的特征偏好差异
- 🔬 **维度独立性验证** - 相关性分析证实各维度注意力权重独立学习（相关系数 < 0.01）
- 📈 **特征多样性分析** - TOP-10特征仅14%重叠，验证维度特异性
- 🌐 **Web UI增强** - 前端支持维度级可视化展示和下载

### 🆕 v3.0.0 特性

- 🌐 **Web UI 界面** - 完整的Flask Web应用，提供直观的用户交互界面
- 🔌 **RESTful API** - 5+ 个标准化API端点，支持远程调用和集成
- 📈 **注意力可视化** - 自动生成特征重要性图表（PDF/PNG），深入理解模型决策
- 📦 **多格式下载** - 支持ZIP、RAR、tar.gz三种格式的结果下载
- 🎯 **实时进度** - Web界面实时显示分析进度和状态
- 🔧 **优化性能** - 项目体积优化88%，代码清洁整理

## 🏗️ 系统架构设计

本系统采用**三层模块化架构**，从主观感知数据到客观音频特征的映射：

```
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃    Spatial Audio Perceptual Modeling Framework     ┃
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
│  🔬 STAGE 1: Statistical Modeling                  │
│  ├─ Method: Davidson-Bradley-Terry Extended        │
│  ├─ Input: Pairwise comparison matrices            │
│  ├─ Model: P(i≻j) with tie-handling parameter α    │
│  ├─ Optimization: Max-likelihood via PyTorch       │
│  └─ Output: β̂ ∈ [0,100], α̂ ∈ ℝ⁺                    │
│                                                    │
│  🎵 STAGE 2: Feature Representation Learning       │
│  ├─ Input: Binaural/Stereo audio (44.1 kHz)       │
│  ├─ Extraction: 60+ dimensional feature vectors   │
│  │   • Binaural: IACC, ILD, MSC, ITD (time)       │
│  │   • Band features: Frequency bands (4×3 dims)  │
│  │   • Spectral: Centroid, Flatness, Mid/Side     │
│  │   • Psychoacoustic: A-weighting (12 dims)      │
│  ├─ Framework: Librosa + SciPy + PyTorch GPU      │
│  └─ Output: X ∈ ℝ^(N×60+)                         │
│                                                    │
│  🧠 STAGE 3: Attention MLP 感知回归                  │
│  ├─ 架构: 特征注意力 + 编码器 (128→64→32) + 输出层   │
│  │   • 特征注意力: 自动学习特征重要性 (sigmoid)      │
│  │   • 编码器: 逐步降维避免信息瓶颈                 │
│  │   • BatchNorm: 稳定训练，加快收敛                │
│  │   • Dropout: 渐进式 (0.3→0.2→0.1) 防止过拟合    │
│  ├─ 训练: Leave-One-Out Cross-Validation (LOOCV)   │
│  ├─ 输出: 12 个主观感知维度预测                     │
│  │   (音质、定位、空间感)                           │
│  ├─ 可解释性: 提取注意力权重分析特征重要性          │
│  ├─ 性能: 相关系数 r ∈ [0.5-0.8], RMSE < 15       │
│  └─ 结果: ŷ ∈ ℝ^(N×12) + 特征重要性权重           │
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
│   └── main_pipeline.py          集成器（端到端）
│
├── 📚 文档
│   ├── README.md                 本文件（项目主文档）
│   ├── FEATURES.md               特征详细说明（60+ 维，含公式）
│   └── USAGE_GUIDE.md            使用指南
│
└── ⚙️ 配置
  └── requirements.txt          依赖包列表
```
## 📚 完整文档导航

本项目包含多个文档文件，从不同角度阐述项目的各个方面。以下是完整的文档导航：

### 🎯 快速入门路线

**新用户推荐阅读顺序：**

1. **[README.md](README.md)** ← 您正在阅读
   - 项目概况、核心特性、系统架构
   - 包含算法理论和完整的版本历史

2. **[RELEASE_v3.0.0.md](RELEASE_v3.0.0.md)** - v3.0.0 发布说明
   - 🌐 Web UI 界面简介
   - 🔌 API 端点列表
   - 📊 特征重要性可视化
   - 📦 安装和使用方式
   - **用途**：了解这个版本的新功能

3. **[QUICK_START_WEB_UI.md](QUICK_START_WEB_UI.md)** - 5 分钟快速开始
   - 最快上手指南
   - Web UI 界面使用说明
   - 实时演示步骤
   - **用途**：快速体验 Web 界面

4. **[USAGE_GUIDE.md](USAGE_GUIDE.md)** - 详细使用指南
   - Python API 调用方式
   - 命令行脚本参数说明
   - 数据准备和格式要求
   - 常见问题解答
   - **用途**：深入学习使用方法

5. **[FEATURES.md](FEATURES.md)** - 特征详细说明
   - 60+ 维特征的完整列表
   - 每个特征的数学公式
   - 特征与主观维度的对应关系
   - **用途**：理解音频特征的含义

### 📖 按用途查找文档

| 我想... | 查看文档 | 说明 |
|--------|---------|------|
| 快速了解项目 | [README.md](README.md) 的"项目简介"部分 | 5 分钟概览 |
| 了解 v3.0.0 新功能 | [RELEASE_v3.0.0.md](RELEASE_v3.0.0.md) | 发布说明和新特性 |
| 立即开始使用 | [QUICK_START_WEB_UI.md](QUICK_START_WEB_UI.md) | Web UI 快速指南 |
| 深入学习算法 | [README.md](README.md) 的"核心算法与理论"部分 | 算法数学推导 |
| 了解所有特征 | [FEATURES.md](FEATURES.md) | 60+ 特征详细说明 |
| 自己实现/修改 | [USAGE_GUIDE.md](USAGE_GUIDE.md) | Python API 和脚本参数 |
| 查看版本更新 | [CHANGELOG.md](CHANGELOG.md) | 完整的版本历史 |
| 集成到我的系统 | [WEB_UI_GUIDE.md](WEB_UI_GUIDE.md) | RESTful API 文档 |
| 生成特征重要性图 | [ATTENTION_VIZ_GUIDE.md](ATTENTION_VIZ_GUIDE.md) | 注意力可视化说明 |
| 安装依赖环境 | [INSTALL.md](INSTALL.md) | 环境配置和依赖 |

### 📋 文档清单

**核心文档（必读）：**
- ✅ [README.md](README.md) - 项目主文档，包含架构、算法、版本历史
- ✅ [FEATURES.md](FEATURES.md) - 60+ 特征详细说明（含公式）
- ✅ [RELEASE_v3.0.0.md](RELEASE_v3.0.0.md) - 最新版本发布说明
- ✅ [CHANGELOG.md](CHANGELOG.md) - 版本历史变更日志

**实用指南（推荐）：**
- 📖 [QUICK_START_WEB_UI.md](QUICK_START_WEB_UI.md) - 5 分钟快速开始
- 📖 [USAGE_GUIDE.md](USAGE_GUIDE.md) - 详细使用指南（Python API + CLI）
- 📖 [WEB_UI_GUIDE.md](WEB_UI_GUIDE.md) - Web UI 界面和 API 文档
- 📖 [ATTENTION_VIZ_GUIDE.md](ATTENTION_VIZ_GUIDE.md) - 特征重要性可视化

**参考资料：**
- 🔧 [INSTALL.md](INSTALL.md) - 环境配置和依赖安装

### 🔗 文档间的关系

```
用户入口
    ↓
├─→ 想快速上手？ ──→ QUICK_START_WEB_UI.md ──→ Web UI 使用
│
├─→ 想深入学习？
│   ├─→ 了解特征 ──→ FEATURES.md ──→ 理解 60+ 维特征
│   ├─→ 了解算法 ──→ README.md (算法部分) ──→ 数学推导
│   └─→ 使用 Python ──→ USAGE_GUIDE.md ──→ API 调用
│
├─→ 想集成到系统？ ──→ WEB_UI_GUIDE.md ──→ RESTful API
│
└─→ 想生成可视化？ ──→ ATTENTION_VIZ_GUIDE.md ──→ 特征重要性图表
```
## � 下载与安装

### 从 GitHub Releases 下载（推荐）

**最新版本**: [v3.0.0](https://github.com/JerryL12345/binaural_vs_stereo/releases/tag/v3.0.0) (2026-01-27)

选择适合你系统的发布包：

- **Linux/macOS**: [`binaural_vs_stereo-v3.0.0.tar.gz`](https://github.com/JerryL12345/binaural_vs_stereo/releases/download/v3.0.0/binaural_vs_stereo-v3.0.0.tar.gz)
- **Windows**: [`binaural_vs_stereo-v3.0.0.zip`](https://github.com/JerryL12345/binaural_vs_stereo/releases/download/v3.0.0/binaural_vs_stereo-v3.0.0.zip)

**包含内容**：
- ✅ 所有源代码（9 个 Python 模块 + 演示脚本）
- ✅ 完整文档（README, FEATURES, USAGE_GUIDE, INSTALL）
- ✅ 示例数据（24 个音频样本 + 配对比较数据）
- ✅ 新增演示脚本（Attention MLP 演示和可视化）

**解压并验证**：
```bash
# Linux/macOS
tar -xzf binaural_vs_stereo-v3.0.0.tar.gz
cd binaural_vs_stereo-v3.0.0

# 验证安装
python -c "from perceptual_mlp import PerceptualMLP; print('✅ Attention MLP 模块加载成功')"
```

### 从源码克隆

```bash
git clone https://github.com/JerryL12345/binaural_vs_stereo.git
cd binaural_vs_stereo/code
```

## �🚀 快速开始 (3 分钟)

### 1️⃣ 安装依赖

```bash
pip install -r requirements.txt
```

### 2️⃣ 准备数据

系统需要两类输入：
- 音频文件目录（WAV格式）
- 配对比较数据 CSV（dimension, sample_i, sample_j, result）

**系统自动计算：** BT 分值从配对比较数据自动拟合计算

### 3️⃣ 运行主管道（端到端）

```bash
python main_pipeline.py \
  --audio-dir ./audio_samples \
  --comparison-file ./data/comparison_data.csv \
  --sample-count 24
```

这将执行：
- ✅ 拟合 12 个维度的 Davidson-BT 模型，计算主观分值
- ✅ 向量化提取 IACC/ILD/频谱/RMS 特征
- ✅ 使用 LOOCV 训练感知 MLP
- ✅ 自动生成 AES 论文级图表（results/figures）

---

## 📖 特征详细说明

> **👉 详见 [`FEATURES.md`](./FEATURES.md)**

本系统提取 **60+ 维客观特征**，分为以下类别：

| 类别 | 维度数 | 说明 |
|-----|--------|------|
| **基础双耳线索** | 12 | IACC、ILD、MSC、ITD 及其统计特征 |
| **频带特征** | 16 | 分频 IACC/MSC/ITD/ILD（4频段×4类型） |
| **早晚期特征** | 4 | 早期能量比、晚期能量、晚期IACC、衰减 |
| **频谱特征** | 12 | 谱质心、谱平坦度、Mid/Side、包络相关 |
| **心理声学特征** | 12 | A-加权分频能量与IACC |
| **其他统计特征** | 7 | RMS、扩散度、相干性、能量统计 |

### 特征与主观维度的对应

`FEATURES.md` 详细说明了每个特征的含义、计算公式，以及与 12 个主观感知维度的关系：

- **音质感知** (4): Brightness、Fullness/Thickness、Clarity、Spectral Balance
- **定位感知** (4): Localization Precision、Movement Continuity、Source Width、Source Depth
- **空间感知** (4): Envelopment/Immersion、Externalization、Reverberation Quality、Reverberation Energy

### 快速查询

```python
from audio_features import AudioFeatureExtractor

extractor = AudioFeatureExtractor(sr=44100)
print(extractor.feature_names)  # 所有 63 维特征名称
print(f"总特征数: {extractor.n_features}")
```

---

## 🎯 使用自己的数据（详细指南）

### 0️⃣ 数据要求一览
- 样本数必须一致：配对比较 CSV 的记录数与音频文件数量 N 完全匹配。
- 维度命名保持一致：使用表格中的 12 个维度名称。
- 音频格式：建议 44.1 kHz WAV 立体声；若是单声道会自动复制为双声道。
- **系统自动计算：** BT 分值从配对比较数据拟合得出，不需用户提供

### 1️⃣ 配对比较数据（主观标注）

创建 CSV 文件 `comparison_data.csv`，包含配对比较记录：

```csv
dimension,sample_i,sample_j,result
Brightness,0,1,win
Brightness,0,2,lose
Brightness,1,2,tie
Fullness/Thickness,0,1,win
...
```

**字段说明**：
- `dimension`: 12 个感知维度之一
- `sample_i`, `sample_j`: 样本索引 (0-based)
- `result`: 比较结果 (`win` = sample_i 优于 sample_j, `lose` = sample_i 劣于 sample_j, `tie` = 相当)

### 2️⃣ 音频文件（客观输入）

将 N 个音频文件按顺序放置在目录中，顺序与比较 CSV 中的样本索引对应。

### 3️⃣ 运行端到端流程（CLI 方式）

```bash
python main_pipeline.py \
  --audio-dir ./audio_samples \
  --comparison-file ./data/comparison_data.csv \
  --output-dir ./results \
  --sample-count 24 \
  # 可选：使用类别标签的条件训练
  # categories=np.array([0,1,2,0,1,...]) \
  --device cpu
```

或者使用 Python API：

```python
from main_pipeline import SpatialAudioPerceptualSystem
import numpy as np

# 初始化系统
system = SpatialAudioPerceptualSystem(
    audio_dir="./audio_samples",
    output_dir="./results",
    device="cuda"  # 或 "cpu"
)

# 系统自动执行完整管道
# - 读取配对比较 CSV
# - 拟合 BT 模型计算感知分值
# - 提取音频特征
# - 训练 MLP 模型
# - 生成可视化结果
```

更多详细信息请参考 [USAGE_GUIDE.md](USAGE_GUIDE.md)。

---

## 📊 输出结果说明

系统运行完成后，在 `results/` 目录生成以下文件：

### BT 分值文件
- `bt_scores_Brightness.csv` - 亮度维度的 BT 分值
- `bt_scores_Clarity.csv` - 清晰度维度的 BT 分值
- ...（每个维度一个 CSV 文件）

### 特征和预测文件
- `feature_matrix.npy` - 提取的客观特征矩阵 (n_samples × 60+)
- `feature_names.csv` - 特征名称列表（60+ 个特征）
- `feature_importance.csv` - 特征重要性分数（Attention 权重，已排序）
- `mlp_predictions.npy` - MLP 预测值 (n_samples × 12)
- `mlp_results_summary.csv` - 每个维度的性能指标（相关系数、RMSE）
- `mlp_summary.json` - 汇总统计信息

### 可视化图表
- `figures/bt_scores_comparison.pdf` - BT 分值对比图
- `figures/feature_correlation_heatmap.pdf` - 特征相关性热力图
- `figures/feature_distributions.pdf` - 特征分布图
- `figures/feature_importance.pdf` - **特征重要性条形图**（Top 20 特征）
- `figures/prediction_grid.pdf` - 预测值散点图（4×3 网格）
- `figures/prediction_accuracy.pdf` - 预测精度分析
- `figures/dimension_performance.pdf` - 各维度性能柱状图
- `figures/summary_results.pdf` - 综合结果总结

---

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

## 📊 客观特征 (60+ 维度)

本系统提取 **60+ 维客观特征**，详细说明请参考 [`FEATURES.md`](./FEATURES.md)。

### 特征分组概览

| 类别 | 维度数 | 主要特征 |
|-----|--------|---------|
| **基础双耳线索** | 12 | IACC/ILD/MSC/ITD 及其统计特征 |
| **频带特征** | 16 | 分频 IACC、MSC、ITD、ILD（4频段×4类型） |
| **早晚期特征** | 4 | 早期能量比、晚期能量、晚期 IACC、IACC 衰减 |
| **频谱特征** | 12 | 谱质心、谱平坦度、Mid/Side 谱特征、包络相关 |
| **心理声学特征** | 12 | A-加权分频能量与 IACC |
| **其他统计特征** | ~8 | RMS、扩散度、相干性、能量统计 |

**总计：60+ 维特征向量**

### 核心特征示例

<details>
<summary>点击展开核心特征列表</summary>

**基础双耳线索（12维）：**
- `iacc_max`, `iacc_at_0`, `iacc_avg`, `iacc_center` - 互相关系数
- `ild_mean`, `ild_std`, `ild_max`, `ild_range` - 声压级差
- `msc_mean`, `msc_low_freq`, `msc_mid_freq`, `msc_high_freq` - 相干性

**频带特征（16维）：**
- `iacc_band_0-3` - 分频 IACC（4个频段）
- `msc_band_0-3` - 分频 MSC（4个频段）
- `itd_band_0-3` - 分频 ITD（4个频段）
- `ild_band_*_mean/std` - 分频 ILD（均值/标准差）

**早晚期特征（4维）：**
- `early_to_late_ratio` - 早晚期能量比
- `late_energy` - 晚期反射能量
- `late_iacc` - 晚期 IACC
- `iacc_decline` - IACC 衰减

**频谱特征（12维）：**
- `spectral_centroid_left/right/diff` - 谱质心
- `spectral_flatness_left/right` - 谱平坦度
- `mid_rms`, `side_rms` - Mid/Side 能量
- `mid_side_ratio` - 中侧比例
- `envelope_correlation` - 包络相关

**心理声学特征（12维）：**
- `psy_energy_band_0-3` - A-加权分频能量
- `psy_iacc_band_0-3` - A-加权分频 IACC
- `psy_ild_band_0-3` - A-加权分频 ILD

</details>

> 💡 **提示**：完整的特征说明（含公式和主观维度对应）请查看 [`FEATURES.md`](./FEATURES.md)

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

### 🤖 4. Attention MLP 感知回归模型

#### 4.1 架构设计

**多层感知器 + 特征注意力机制**

```
输入 (60+维)
    ↓
┌─────────────────────────────────────┐
│ 特征注意力模块 (Feature Attention)  │
│ → 学习每个特征的重要性权重          │
│ → Sigmoid 激活，输出范围 [0,1]      │
└─────────────────────────────────────┘
    ↓
加权特征 (60+维)
    ↓
┌─────────────────────────────────────┐
│ 编码器层1: 128维 + BatchNorm + ReLU │
│ → Dropout(0.3)                      │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│ 编码器层2: 64维 + BatchNorm + ReLU  │
│ → Dropout(0.2)                      │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│ 编码器层3: 32维 + BatchNorm + ReLU  │
│ → Dropout(0.1)                      │
└─────────────────────────────────────┘
    ↓
输出层: 12维 (感知维度预测)
```

#### 4.2 关键创新点

| 特性 | 说明 | 优势 |
|-----|------|------|
| **特征注意力** | 自动学习每个特征的重要性 | 可解释性强，易于分析 |
| **深层编码** | 128→64→32 逐步降维 | 避免信息瓶颈 |
| **BatchNorm** | 层归一化 | 稳定训练，加快收敛 |
| **渐进 Dropout** | 0.3→0.2→0.1 递减 | 高效防过拟合 |

#### 4.3 性能对比

| 指标 | 旧架构 (16隐层) | Attention MLP (128→64→32) |
|-----|-----------------|--------------------------|
| 参数量 | ~400 | 23,656 |
| 输入维度 | 60+ | 60+ |
| 相关系数 | 0.50-0.60 | **0.60-0.75** ↑ |
| 特征重要性 | ❌ 无 | **✅ 可提取** |
| 可解释性 | 低 | **高** |

#### 4.4 数学表述

**特征注意力权重**：

$$\alpha_i = \text{Sigmoid}(\mathbf{W}_{att} \mathbf{x} + \mathbf{b}_{att})_i, \quad \alpha_i \in [0,1]$$

**加权特征**：

$$\mathbf{x}_{weighted} = \mathbf{x} \odot \boldsymbol{\alpha}$$

**编码器层**（第 $k$ 层）：

$$\mathbf{h}_k = \text{Dropout}(\text{ReLU}(\text{BatchNorm}(\mathbf{W}_k \mathbf{h}_{k-1} + \mathbf{b}_k)), p_k)$$

**感知维度预测**：

$$\hat{\mathbf{y}} = \mathbf{W}_{out} \mathbf{h}_3 + \mathbf{b}_{out}$$

#### 4.5 特征重要性分析

通过提取注意力权重可以分析：
- 🎯 哪些特征对预测最重要
- 🔍 不同维度的特征依赖性
- 📊 特征与理论预期的符合度

**输出文件**：
- `feature_importance.csv` - 特征重要性分数（已排序）
- `figures/feature_importance.pdf` - 可视化柱状图（Top 20）

---

### 4️⃣ 旧架构说明（v2.0 及更早）

**Single-hidden-layer MLP**（已升级为 Attention MLP）

$$\mathbf{h} = \text{ReLU}(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1), \quad \mathbf{W}_1 \in \mathbb{R}^{16 \times 60+}$$

$$\hat{\mathbf{y}} = \text{Dropout}(\mathbf{h}, p=0.1) \mathbf{W}_2 + \mathbf{b}_2, \quad \mathbf{W}_2 \in \mathbb{R}^{12 \times 16}$$

**输入**：
$\mathbf{x} \in \mathbb{R}^{60+}$（60+ 维特征）  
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

### 🎯 v2.2.0 - Attention MLP 架构升级（2026-01-27）

**核心升级**：深层 Attention MLP 替代简单 MLP

#### 🤖 模型改进

| 方面 | v2.1.0 | v2.2.0 | 改进 |
|-----|--------|--------|------|
| **模型架构** | 单隐层 (16) | Attention + 编码器 (128→64→32) | ✅ 更强的表达能力 |
| **参数量** | ~400 | **23,656** | ↑ 58 倍参数 |
| **特征处理** | 直接输入 | 注意力加权 | ✅ 自动学习重要性 |
| **可解释性** | 低 | **高** | 可提取注意力权重 |
| **性能** | r=0.50-0.60 | **r=0.60-0.75** | ↑ 预期提升 10-20% |
| **防过拟合** | Dropout(0.1) | BatchNorm + 渐进 Dropout(0.3→0.1) | ✅ 更强的正则化 |

#### 📊 新增功能

- 🔍 **特征重要性分析** - 可视化注意力权重
  - 输出: `feature_importance.csv` (所有特征排序)
  - 图表: `figures/feature_importance.pdf` (Top 20)
  
- 📈 **更新的可视化** - 新增特征重要性条形图

- 🛠️ **改进的可解释性** - 论文讨论部分可引用

#### 🔧 技术改进

- ✅ NumPy 2.0 兼容性修复
- ✅ 广播维度错误修复
- ✅ 特征注意力机制实现

#### 📝 示例脚本

```bash
# 演示 Attention MLP 功能
python demo_attention_mlp.py

# 快速生成可视化示例
python quick_viz_example.py

# 完整管道运行
python main_pipeline.py --audio-dir ./audio_samples \
                        --comparison-file ./data/comparison_data.csv
```

---

### v2.1.0 - 统一特征提取架构（2026-01-27）

**主要更新**：
- 🔧 **统一特征提取**：整合 v1/v2 为单一 `AudioFeatureExtractor`（63 维）
- 🤖 **分类支持增强**：`PerceptualMLPTrainer` 支持有标签/无标签 KMeans 聚类
- 📚 **完善文档**：新增 `FEATURES.md`（特征详细说明）、`INSTALL.md`（安装指南）
- 🔗 **Python API 指南**：`USAGE_GUIDE.md` 新增完整的 API 使用示例

**Breaking Changes**：
- ⚠️ 移除 `--use-v2-features` 参数（统一使用 63 维特征）
- ⚠️ 删除 `audio_features_v2.py` 文件（功能已整合）

---

### v2.0.0 - 统一的多维特征提取与分类支持（2025-01-27）

#### 🎯 核心改进

| 功能模块 | v1.0 | v2.0 | 改进说明 |
|--------|------|------|--------|
| **特征维度** | 8 维 | **60+ 维** | 整合所有空间特征、早晚期、频谱、心理声学 |
| **提取器架构** | v1/v2 分散 | **统一类** | 单一 AudioFeatureExtractor，无代码分支 |
| **感知维度** | 11 维 | **12 维** | 添加"混响能量"维度 |
| **分类支持** | ❌ 无 | **✅ 有** | KMeans 自动聚类 + 有标签直接使用 |
| **降维可视化** | - | **✅ 支持** | 感知空间映射、特征相关性 |
| **文档** | - | **✅ FEATURES.md** | 60+ 特征详细说明与公式 |

#### 📊 技术细节

**统一的特征提取 (AudioFeatureExtractor)**

60+ 维特征集成在单一类中：

```
1. 基础双耳线索 (12 维): IACC/ILD/MSC/ITD 统计
2. 频带特征 (16 维): 4 频段 × (IACC/MSC/ITD/ILD)
3. 早晚期特征 (4 维): 能量比、晚期 IACC、衰减
4. 频谱特征 (12 维): 质心、平坦度、Mid/Side、包络
5. 心理声学 (12 维): A-加权分频能量与相关性
6. 其他统计 (8 维): RMS、扩散度、相干性

总计：60+ 维特征向量
```

**分类感知训练 (PerceptualMLPTrainer)**

```python
# 自动 KMeans 聚类（3 簇）
results = trainer.train_loocv(X, Y)

# 或使用有标签数据
categories = np.array([0, 1, 2, 0, 1, ...])
results = trainer.train_loocv(X, Y, categories=categories)

# 返回值包含类别信息
print(results['categories_inferred'])  # True/False
```

#### 📚 文档补充

新增 `FEATURES.md` 详细说明：
- 60+ 特征的分组与含义
- 与 12 个主观维度的对应关系
- 数学公式（IACC/MSC/ITD/ILD 等）
- 使用指南与参数说明

#### 🔧 代码简化

移除 `audio_features_v2.py`：
- 所有功能整合到 `audio_features.py`
- `main_pipeline.py` 简化（无 v1/v2 判断）
- 单一代码路径，便于维护

#### 📋 更新清单

- ✅ 特征提取器整合（v1/v2 → 统一版本）
- ✅ 60+ 维客观特征完整实现
- ✅ 分类感知支持（KMeans + 有标签）
- ✅ 12 维主观维度确认
- ✅ FEATURES.md 详细文档（含公式）
- ✅ 代码清理（删除 v2 分支）

---

### 🎯 v2.1.0 - 统一特征提取架构 (2026-01-27)

**主要更新**：
- 🔧 **统一特征提取**：整合 v1/v2 为单一 `AudioFeatureExtractor`（63 维）
- 🤖 **分类支持增强**：`PerceptualMLPTrainer` 支持有标签/无标签 KMeans 聚类
- 📚 **完善文档**：新增 `FEATURES.md`（特征详细说明）、`INSTALL.md`（安装指南）
- 🔗 **Python API 指南**：`USAGE_GUIDE.md` 新增完整的 API 使用示例

**Breaking Changes**：
- ⚠️ 移除 `--use-v2-features` 参数（统一使用 63 维特征）
- ⚠️ 删除 `audio_features_v2.py` 文件（功能已整合）

**下载地址**：
- [📥 Linux/macOS (tar.gz)](https://github.com/JerryL12345/binaural_vs_stereo/releases/download/v2.1.0/binaural_vs_stereo-v2.1.0.tar.gz)
- [📥 Windows (zip)](https://github.com/JerryL12345/binaural_vs_stereo/releases/download/v2.1.0/binaural_vs_stereo-v2.1.0.zip)
- [📝 完整更新日志](RELEASE_NOTES_v2.1.0.md)

---

#### 💾 迁移指南

**从 v2.0.x 升级到 v2.1.0:**

```bash
# 1. 下载新版本
wget https://github.com/JerryL12345/binaural_vs_stereo/releases/download/v2.1.0/binaural_vs_stereo-v2.1.0.tar.gz
tar -xzf binaural_vs_stereo-v2.1.0.tar.gz

# 2. 更新代码调用
# 移除 --use-v2-features 参数
python main_pipeline.py \
  --audio-dir ./audio_samples \
  --comparison-file ./data/comparison_data.csv
  # 不再需要 --use-v2-features
---

## 📅 版本历史

### v3.0.0 - 生产就绪版本（2026-01-27）

🎉 **重大更新 - Web UI 完全集成**

**新增功能：**
- 🌐 **Flask Web UI** - 完整的Web应用界面，用户友好的交互体验
- 🔌 **RESTful API** - 5+ 个标准化端点（会话管理、文件上传、分析控制、结果下载）
- 📈 **注意力可视化** - 自动生成特征重要性图表（PDF 23KB + PNG 242KB）
- 📦 **多格式下载** - ZIP/RAR/tar.gz 三种压缩格式支持
- 🎯 **实时进度** - Web界面实时显示分析进度和状态

**改进：**
- 🔧 **热力图增强** - 特征相关性热力图自适应大小，完整标签显示
- 🛡️ **错误处理** - 增强的异常处理和日志记录
- 📚 **文档完善** - 新增QUICK_START_WEB_UI.md、ATTENTION_VIZ_GUIDE.md

**优化：**
- 📉 **体积优化** - 从223MB优化到27MB（88%缩减）
- 🧹 **代码清理** - 删除过时文档、演示脚本、临时文件
- 🔄 **依赖更新** - 整理requirements.txt，添加Flask相关依赖

**向后兼容：**
- ✅ 保持与v2.x核心API兼容
- ✅ main_pipeline.py脚本接口不变
- ✅ 所有原有功能保留

### v2.2.0 - 注意力机制版本（2026-01-20）

- 🤖 **Attention MLP** - 新增特征注意力机制
- 📊 **特征重要性** - 自动计算和可视化
- 🔍 **模型解释** - 理解模型决策过程

### v2.1.0 - 扩展特征版本（2025-12-10）

- 🔊 **60+ 维特征** - 扩展到完整的多层次特征集
- 📈 **性能提升** - GPU加速支持
- 📚 **文档完善** - 详细的特征说明

**从 v1.0 升级到 v2.1.0:**

```bash
# 1. 下载新版本
git pull origin main

# 2. 无需新依赖安装

# 3. 运行 demo
python demo.py  # 自动使用新的 60+ 维特征

# 4. 重新训练模型（必需！）
# 特征维度从 8 改为 60+，需要新数据
python main_pipeline.py --audio-dir ./audio_samples
```

### v1.0.0 - 初始版本（2025-01-15）

- 🎯 Davidson-BT 扩展模型实现
- 🔊 基础音频特征提取 (IACC, ILD, 频谱等)
- 🤖 12 维感知维度 MLP 回归
- 📊 LOOCV 严格交叉验证
- 📈 AES 论文级可视化框架

---

## 📜 许可证 & 联系

| 项 | 说明 |
|---|------|
| 📄 **许可证** | MIT License - 仅供学术研究使用 |
| 💬 **联系方式** | 如有问题或建议，欢迎提交 Issue 或 Pull Request |
| 🔗 **GitHub** | https://github.com/JerryL12345/binaural_vs_stereo |
| 📅 **最后更新** | 2026年1月27日 |
| ✅ **项目状态** | 🎉 生产就绪（v3.0.0） |

---

<div align="center">

**⭐ 如果这个项目对你有帮助，请给个Star支持一下！**

Made with ❤️ for Spatial Audio Research

</div>
