# 空间音频主客观映射与感知建模系统
# Spatial Audio Perceptual Modeling System

## 项目简介

本系统实现了一个完整的空间音频感知建模框架，用于Dolby Atmos 双耳 vs 立体声渲染对比研究。通过整合三个核心模块，实现从主观听觉评估到客观音频特征的映射。

## 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│  Spatial Audio Perceptual Modeling System                   │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌──────────────────┐  ┌──────────────────┐                 │
│  │  Main Pipeline   │  │    Data Utils    │                 │
│  │                  │  │                  │                 │
│  │  • integrate     │  │  • comparison    │                 │
│  │  • orchestrate   │  │    data loading  │                 │
│  │  • export        │  │  • file org      │                 │
│  └──────────────────┘  └──────────────────┘                 │
│         │                      │                             │
│         └──────────┬───────────┘                             │
│                    ▼                                          │
│  ┌──────────────────────────────────────────────┐           │
│  │  Three Core Modules                          │           │
│  ├──────────────────────────────────────────────┤           │
│  │                                               │           │
│  │  TASK 1: Davidson-BT Extended Model         │           │
│  │  ─────────────────────────────────────────  │           │
│  │  • MLE optimization via PyTorch              │           │
│  │  • Handles win/lose/tie comparisons          │           │
│  │  • Outputs: β (perception scores 0-100)     │           │
│  │            α (tie threshold parameter)       │           │
│  │  • Paper: Davidson & Beaver (1977)          │           │
│  │                                               │           │
│  │  TASK 2: Audio Feature Extraction           │           │
│  │  ─────────────────────────────────────────  │           │
│  │  • Sliding window (1s, no overlap)           │           │
│  │  • IACC: Inter-aural cross-correlation      │           │
│  │  • ILD: Inter-aural level difference        │           │
│  │  • Spectral: Centroid, Flatness, RMS       │           │
│  │  • Statistical aggregation: Mean & Std      │           │
│  │  • Framework: Librosa + PyTorch             │           │
│  │                                               │           │
│  │  TASK 3: Perceptual MLP Regression         │           │
│  │  ─────────────────────────────────────────  │           │
│  │  • Architecture: Linear → ReLU → Linear     │           │
│  │  • Hidden dimension: 16, Dropout: 0.1      │           │
│  │  • Training: Leave-One-Out CV               │           │
│  │  • Outputs: 12 perceptual dimensions        │           │
│  │  • Metrics: Pearson r, RMSE                 │           │
│  │                                               │           │
│  └──────────────────────────────────────────────┘           │
│                    │                                          │
│                    ▼                                          │
│  ┌──────────────────────────────────────────────┐           │
│  │  Utilities                                   │           │
│  ├──────────────────────────────────────────────┤           │
│  │  • Config management                        │           │
│  │  • Results I/O                              │           │
│  │  • Logging and visualization               │           │
│  └──────────────────────────────────────────────┘           │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

## 项目结构

```
code/
├── davidson_bt_model.py          # TASK 1: Davidson-BT 扩展模型
├── audio_features.py               # TASK 2: 音频特征提取器
├── perceptual_mlp.py               # TASK 3: 感知 MLP 模型
├── main_pipeline.py                # 主管道集成器
├── data_utils.py                   # 数据管理和 I/O 工具
├── config.py                       # 配置管理
├── demo.py                         # 演示脚本
├── requirements.txt                # 依赖包
└── README.md                       # 本文件
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行演示

```bash
python demo.py
```

这将展示：
- Davidson-BT 模型拟合
- 音频特征提取
- MLP 模型训练
- 完整系统工作流程

### 3. 使用自己的数据

#### 3.1 准备配对比较数据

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

#### 3.2 准备音频文件

组织目录结构：

```
audio_samples/
├── Binaural/
│   ├── Film_001.wav
│   ├── Film_002.wav
│   ├── Pop_001.wav
│   ├── Pop_002.wav
│   ├── Classical_001.wav
│   ├── Classical_002.wav
│   └── ...
└── Stereo/
    ├── Film_001.wav
    ├── Film_002.wav
    └── ...
```

#### 3.3 创建处理脚本

```python
from main_pipeline import SpatialAudioPerceptualSystem
from data_utils import ComparisonDataManager

# 初始化系统
system = SpatialAudioPerceptualSystem(
    audio_dir='./audio_samples',
    output_dir='./results',
    device='cuda'  # 使用 GPU 加速
)

# 加载配对比较数据
comparison_data = ComparisonDataManager.load_from_json(
    'path/to/comparison_data.json'
)

# 验证数据
for dim_name, matrices in comparison_data.items():
    ComparisonDataManager.validate_matrices(
        matrices['win_matrix'],
        matrices['lose_matrix'],
        matrices['tie_matrix']
    )

# 拟合 BT 模型
bt_results = system.fit_bt_models(comparison_data)

# 提取音频特征
audio_files = [...]  # 您的音频文件列表
X_features = system.extract_audio_features(audio_files)

# 收集 BT 分值（12 个维度）
Y_bt_scores = np.array([
    bt_results[dim]['beta_scores'] 
    for dim in PerceptualMLP.PERCEPTUAL_DIM_NAMES
]).T

# 训练 MLP 模型
mlp_results = system.train_perceptual_mlp(
    X=X_features,
    Y=Y_bt_scores,
    hidden_dim=16,
    learning_rate=0.001,
    max_epochs=500,
    train_single_dims=True  # 为每个维度训练单独模型
)

# 保存结果
system.save_results()
```

## 主观感知维度 (12 个)

### 音质 (Timbral Quality) - 4 维度
1. **Brightness (明亮度)** - 由频谱质心 (Spectral Centroid) 驱动
2. **Fullness/Thickness (厚重感)** - 低频能量和频谱展度
3. **Clarity (清晰度)** - 瞬态和谐波含量
4. **Spectral Balance (频谱均衡)** - 频率分布均匀性

### 定位 (Localization) - 4 维度
5. **Localization Precision (定位精准度)** - IACC 和 ILD 一致性
6. **Movement Continuity (移动连续性)** - 时间平滑性
7. **Source Width (声源宽度/ASW)** - 空间展度，受 IACC 影响
8. **Source Depth (声源深度)** - 前后空间感

### 空间感 (Spatial Impression) - 4 维度
9. **Envelopment/Immersion (包围感/沉浸感)** - 周围感，受 ILD 影响
10. **Externalization (声音外化感)** - 头外效应程度
11. **Reverberation Quality (混响质量)** - 混响特性
12. **Reverberation Energy (混响能量)** - 混响能量水平

## 客观特征 (8 维度)

### 双耳特征
- `iacc_mean` - 平均互相关系数
- `iacc_std` - 互相关标准差
- `ild_mean` - 平均电平差 (dB)
- `ild_std` - 电平差标准差

### 频谱特征
- `spec_centroid_mean` - 平均频谱质心 (Hz)
- `spec_centroid_std` - 频谱质心标准差
- `spec_flatness_mean` - 平均频谱平坦度
- `spec_flatness_std` - 频谱平坦度标准差

## 核心算法

### 1. Davidson-BT 模型

**概率模型**:
$$P(i > j) = \frac{\exp(\beta_i)}{\exp(\beta_i) + \exp(\beta_j) + \alpha\sqrt{\exp(\beta_i)\exp(\beta_j)}}$$

**最大似然估计**:
$$\mathcal{L} = \sum w_{ij}\log P(i>j) + \sum t_{ij}\log P(\text{tie}) + \sum l_{ij}\log P(j>i)$$

**优化**: Adam optimizer，PyTorch 后端

### 2. IACC 计算

时间域互相关系数 (±1ms 内):
$$\text{IACC} = \max_{|\tau| \leq 1ms} \frac{\text{Cov}(L(t), R(t+\tau))}{\sigma_L \sigma_R}$$

- 高 IACC: 左右声道相关性强（立体声）
- 低 IACC: 左右声道相关性弱（空间性强）

### 3. ILD 计算

$$\text{ILD} = 20\log_{10}\frac{\text{RMS}_L}{\text{RMS}_R} \text{ (dB)}$$

### 4. MLP 架构

```
Input (8) → Linear(16) → ReLU → Dropout(0.1) → Linear(12) → Output
```

- 隐层维度: 16
- 激活函数: ReLU
- 丢弃率: 10%
- 输出维度: 12 (各感知维度)

### 5. LOOCV 训练

对每个样本 $i$:
1. 用剩余 $N-1$ 个样本训练模型
2. 在样本 $i$ 上测试
3. 计算预测值 vs 真实值相关性

## 输出说明

### bt_scores_{dimension}.csv
```
item_index,bt_score
0,45.23
1,67.89
...
```

### feature_matrix.npy
形状: (n_samples, 8)

### feature_names.csv
特征名称列表

### mlp_results_summary.csv
```
dimension_idx,dimension_name,correlation,rmse
0,Brightness,0.5234,12.34
1,Fullness/Thickness,0.6123,11.45
...
```

### mlp_summary.json
```json
{
  "mean_correlation": 0.5678,
  "mean_rmse": 11.89,
  "n_samples": 24,
  "n_dimensions": 12
}
```

## 性能优化

### 1. GPU 加速
```python
system = SpatialAudioPerceptualSystem(
    audio_dir='./audio_samples',
    output_dir='./results',
    device='cuda'  # 使用 GPU
)
```

### 2. 批处理特征提取
```python
X_features = system.extract_audio_features(audio_files)
```

### 3. 并行 LOOCV
使用多进程处理多个维度

## 预期结果

### 双耳 vs 立体声 (参考文献):
- **IACC**: 立体声 > 双耳
- **ILD**: 存在显著差异
- **定位精准度**: 双耳通常更好
- **沉浸感**: 双耳通常更好

### MLP 模型性能:
- 一般相关系数范围: 0.3 - 0.7
- 取决于特征-维度相关性
- LOOCV RMSE: 10-20 分 (0-100 分数)

## 故障排除

### 问题 1: IACC 计算缓慢
**解决方案**: 
- 使用 GPU (`device='cuda'`)
- 减小 `window_duration`
- 增加 `overlap`

### 问题 2: 低相关性
**可能原因**:
- 特征数量不足
- 样本大小过小
- 人类评估数据质量问题
- 模型过度正则化

**改进方案**:
- 添加更多音频特征 (梅尔频率倒谱系数等)
- 增加样本数量
- 调整超参数
- 使用更复杂的模型架构

### 问题 3: 内存不足
**解决方案**:
- 减小 `batch_size`
- 减小音频窗口大小
- 使用数据生成器而非一次加载全部

## 引用和参考

### 论文:
1. Davidson, R. R., & Beaver, R. J. (1977). On extending the Bradley-Terry model to accommodate ties in paired comparison experiments. *Journal of the American Statistical Association*, 72(358), 320-328.

2. Bradley, R. A., & Terry, M. E. (1952). Rank analysis of incomplete block designs: I. The method of paired comparisons. *Biometrika*, 39(3/4), 324-345.

### 教程:
- Librosa 文档: https://librosa.org/
- PyTorch 官方教程: https://pytorch.org/tutorials/
- 双耳音频处理: https://www.aes.org/

## 许可证

本项目仅供学术研究使用。

## 联系方式

如有问题或建议，请联系项目维护者。

---

**最后更新**: 2026年1月22日
