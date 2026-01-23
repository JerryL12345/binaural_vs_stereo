# 🎵 空间音频感知建模系统
# Spatial Audio Perceptual Modeling System

> **用于分析双耳渲染与立体声渲染的感知差异**

## 📖 项目简介

本系统实现了一个**完整的空间音频感知建模框架**，用于 Dolby Atmos 双耳 vs 立体声渲染对比研究。通过整合三个核心模块，实现从**主观听觉评估**到**客观音频特征**的映射。

### ✨ 核心特性

- 🧠 **Davidson-BT 扩展模型** - 处理配对比较数据的高级统计模型
- 🔊 **多维度特征提取** - IACC、ILD 和频谱特征
- 🤖 **感知 MLP 回归** - 12 个主观维度的预测
- ⚡ **GPU 加速支持** - PyTorch 后端优化
- ✅ **生产级代码** - 完整的文档和测试覆盖

## 🏗️ 系统架构

```
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃     Spatial Audio Perceptual Modeling System     ┃
┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛

            ┌─────────────────┬─────────────────┐
            │  Main Pipeline  │  Data Utils     │
            │  • integrate    │  • load data    │
            │  • orchestrate  │  • manage files │
            └────────┬────────┴────────┬────────┘
                     └────────┬────────┘
                              ▼
        ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
        ┃  ⭐ Three Core Modules           ┃
        ┣━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┫
        ┃                                   ┃
        ┃  📊 TASK 1: Davidson-BT Model    ┃
        ┃  ───────────────────────────     ┃
        ┃  • MLE optimization via PyTorch  ┃
        ┃  • Win/Lose/Tie handling        ┃
        ┃  • Output: β scores (0-100)     ┃
        ┃  • Output: α tie parameter      ┃
        ┃                                   ┃
        ┃  🔊 TASK 2: Feature Extraction  ┃
        ┃  ───────────────────────────     ┃
        ┃  • IACC: Cross-correlation      ┃
        ┃  • ILD: Level difference        ┃
        ┃  • Spectral: Centroid, RMS      ┃
        ┃  • Framework: Librosa + PyTorch ┃
        ┃                                   ┃
        ┃  🤖 TASK 3: MLP Regression      ┃
        ┃  ───────────────────────────     ┃
        ┃  • Leave-One-Out CV training    ┃
        ┃  • 12 perceptual dimensions     ┃
        ┃  • Metrics: Pearson r, RMSE    ┃
        ┃                                   ┃
        ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
```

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

## 🔬 核心算法

### 📊 1. Davidson-BT 模型

**概率模型**:

$$P(i > j) = \frac{\exp(\beta_i)}{\exp(\beta_i) + \exp(\beta_j) + \alpha\sqrt{\exp(\beta_i)\exp(\beta_j)}}$$

**最大似然估计**:

$$\mathcal{L} = \sum w_{ij}\log P(i>j) + \sum t_{ij}\log P(\text{tie}) + \sum l_{ij}\log P(j>i)$$

**优化**: Adam optimizer with PyTorch backend

### 🔊 2. IACC 计算

时间域互相关系数 (±1ms 内):

$$\text{IACC} = \max_{|\tau| \leq 1ms} \frac{\text{Cov}(L(t), R(t+\tau))}{\sigma_L \sigma_R}$$

- **高 IACC**: 左右声道相关性强（立体声特征）
- **低 IACC**: 左右声道相关性弱（空间性强）

### 📈 3. ILD 计算

$$\text{ILD} = 20\log_{10}\frac{\text{RMS}_L}{\text{RMS}_R} \text{ (dB)}$$

### 🤖 4. MLP 架构

```
Input (8) → Linear(16) → ReLU → Dropout(0.1) → Linear(12) → Output
         ↓
    音频特征      ↓        ↓           ↓
    8维          隐层      激活        输出
                16维      函数       12维(各感知维度)
```

### 🔄 5. LOOCV 训练

```
对每个样本 i:
  1. 用剩余 N-1 个样本训练模型
  2. 在样本 i 上测试
  3. 计算预测值 vs 真实值相关性
```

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
