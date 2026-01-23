# 快速启动指南
# Quick Start Guide

## 🚀 30秒快速开始

### 1. 安装依赖包
```bash
pip install -r requirements.txt
```

### 2. 运行演示
```bash
python demo.py
```

### 3. 查看结果
演示将生成日志输出，展示：
- Davidson-BT 模型的拟合结果
- 音频特征提取的原理
- MLP 模型的 LOOCV 训练过程

---

## 📚 三个核心模块

### 模块 1: Davidson-BT 扩展模型 (davidson_bt_model.py)
**用途**: 从配对比较数据计算感知得分

```python
from davidson_bt_model import DavidsonBTExtended

# 创建模型
model = DavidsonBTExtended(n_items=24)

# 拟合模型 (需要三个比较矩阵)
beta_scores, alpha = model.fit(
    win_matrix,    # 项目 i 胜过 j 的次数
    lose_matrix,   # 项目 i 输给 j 的次数
    tie_matrix     # 项目 i 与 j 平局的次数
)

# 输出:
# - beta_scores: 24 个样本的感知分值 (0-100)
# - alpha: 平局阈值参数
```

**输入矩阵格式** (n_items, n_items):
- (i, j) 单元格: 样本 i 在这个比较中对样本 j 的结果
- 对角线必须为 0 (没有自身比较)
- 矩阵应该基本上是反对称的

---

### 模块 2: 音频特征提取 (audio_features.py)
**用途**: 从音频文件提取客观特征

```python
from audio_features import AudioFeatureExtractor

# 创建提取器
extractor = AudioFeatureExtractor(
    sr=44100,              # 采样率
    window_duration=1.0,   # 窗口大小 (秒)
    overlap=0.0            # 无重叠
)

# 提取单个文件的特征
features = extractor.extract_features(
    'path/to/audio.wav',
    is_binaural=True
)

# 批处理多个文件
feature_matrix = extractor.extract_batch(
    audio_files_list,
    is_binaural=True
)
```

**输出特征** (8个):
1. `iacc_mean` - 平均互相关系数
2. `iacc_std` - 互相关标准差
3. `ild_mean` - 平均电平差 (dB)
4. `ild_std` - 电平差标准差
5. `spec_centroid_mean` - 平均频谱质心 (Hz)
6. `spec_centroid_std` - 频谱质心标准差
7. `spec_flatness_mean` - 平均频谱平坦度
8. `spec_flatness_std` - 频谱平坦度标准差

**关键参数**:
- IACC (Inter-Aural Cross-Correlation): 衡量左右声道的相关性
  - 高值 (> 0.7): 高度相关 (立体声)
  - 低值 (< 0.3): 低相关性 (空间性强)
- ILD (Inter-Aural Level Difference): 左右声道的能量差异
  - 单位: dB
  - 正值: 左声道更响
  - 负值: 右声道更响

---

### 模块 3: 感知 MLP 模型 (perceptual_mlp.py)
**用途**: 使用 LOOCV 将客观特征映射到主观评分

```python
from perceptual_mlp import PerceptualMLPTrainer

# 创建训练器
trainer = PerceptualMLPTrainer(
    input_dim=8,           # 8个客观特征
    hidden_dim=16,         # 隐层16个神经元
    learning_rate=0.001,   # 学习率
    batch_size=4,
    max_epochs=500,
    device='cpu'           # 使用 'cuda' 加速
)

# LOOCV 训练
# X: (n_samples, 8) 客观特征
# Y: (n_samples, 12) 主观评分
results = trainer.train_loocv(X, Y)

# 输出:
# - predictions: 模型预测的评分
# - correlations: 各维度的 Pearson 相关系数
# - rmse: 各维度的 RMSE
# - mean_correlation: 平均相关系数
# - mean_rmse: 平均 RMSE
```

**12个感知维度**:

| # | 维度 | 描述 |
|---|------|------|
| 1 | Brightness | 明亮度 (由频谱质心驱动) |
| 2 | Fullness/Thickness | 厚重感 |
| 3 | Clarity | 清晰度 |
| 4 | Spectral Balance | 频谱均衡 |
| 5 | Localization Precision | 定位精准度 (IACC 驱动) |
| 6 | Movement Continuity | 移动连续性 |
| 7 | Source Width | 声源宽度 (ASW) |
| 8 | Source Depth | 声源深度 |
| 9 | Envelopment/Immersion | 包围感/沉浸感 |
| 10 | Externalization | 外化感 |
| 11 | Reverberation Quality | 混响质量 |
| 12 | Reverberation Energy | 混响能量 |

---

## 📊 完整工作流程示例

```python
import numpy as np
from davidson_bt_model import DavidsonBTExtended
from audio_features import AudioFeatureExtractor
from perceptual_mlp import PerceptualMLPTrainer, PerceptualMLP

# ============================================
# STEP 1: 拟合 BT 模型 (从人类听觉测试数据)
# ============================================
n_samples = 24
comparison_data = {}

for dim in PerceptualMLP.PERCEPTUAL_DIM_NAMES:
    # 这里假设您有真实的比较矩阵
    win_matrix = ...    # (24, 24)
    lose_matrix = ...   # (24, 24)
    tie_matrix = ...    # (24, 24)
    
    model = DavidsonBTExtended(n_items=n_samples)
    beta_scores, alpha = model.fit(
        win_matrix, lose_matrix, tie_matrix
    )
    comparison_data[dim] = beta_scores

# 将 BT 分值组织成矩阵
Y_bt = np.array([comparison_data[dim] for dim in PerceptualMLP.PERCEPTUAL_DIM_NAMES]).T
# Y_bt.shape: (24, 12)

# ============================================
# STEP 2: 提取客观特征 (从音频文件)
# ============================================
extractor = AudioFeatureExtractor(sr=44100)
audio_files = [...]  # 24个音频文件的路径
X_features = extractor.extract_batch(audio_files)
# X_features.shape: (24, 8)

# ============================================
# STEP 3: 训练 MLP 模型 (LOOCV)
# ============================================
trainer = PerceptualMLPTrainer(
    input_dim=8,
    hidden_dim=16,
    max_epochs=500,
    device='cpu'
)

results = trainer.train_loocv(X_features, Y_bt)

# ============================================
# STEP 4: 分析结果
# ============================================
print(f"平均相关系数: {results['mean_correlation']:.4f}")
print(f"平均 RMSE: {results['mean_rmse']:.4f}")

for dim, corr, rmse in zip(
    results['dimension_names'],
    results['correlations'],
    results['rmse']
):
    print(f"{dim}: r={corr:.4f}, RMSE={rmse:.4f}")
```

---

## 🎯 关键结果指标

### Pearson 相关系数 (r)
- **解释**: 预测值与实际值之间的线性相关性
- **范围**: -1 到 1
- **含义**:
  - r ≈ 1: 完美正相关
  - r ≈ 0: 无相关性
  - r ≈ -1: 完美负相关
- **参考范围**: 
  - 同类研究中通常为 0.3-0.7
  - 空间音频领域: 0.4-0.8

### RMSE (Root Mean Square Error)
- **含义**: 预测分值与实际分值的平均差异
- **单位**: 分值单位 (0-100分制中: 0-100)
- **参考范围**:
  - 优秀: < 10 分
  - 良好: 10-15 分
  - 可接受: 15-20 分

---

## 🔧 常见配置

### 快速测试 (快但可能不准确)
```python
trainer = PerceptualMLPTrainer(
    hidden_dim=8,
    learning_rate=0.01,
    max_epochs=100,
    device='cpu'
)
```

### 标准配置 (平衡速度与精度)
```python
trainer = PerceptualMLPTrainer(
    hidden_dim=16,
    learning_rate=0.001,
    max_epochs=500,
    device='cpu'
)
```

### 高精度配置 (慢但更准确)
```python
trainer = PerceptualMLPTrainer(
    hidden_dim=32,
    learning_rate=0.0005,
    max_epochs=1000,
    device='cuda'  # 使用 GPU
)
```

---

## 📁 输入数据格式

### 音频文件
- **格式**: WAV
- **采样率**: 任意 (系统自动重采样至 44.1kHz)
- **声道**: 立体声 (2 通道)
- **时长**: 建议 30 秒
- **位深**: 16-bit 或 24-bit

### 配对比较矩阵
```python
# (i, j) 单元格表示样本 i 与样本 j 比较的结果
# win_matrix[i, j] = i 胜过 j 的次数
win_matrix = np.array([
    [0, 3, 1, 2, ...],      # 样本 0
    [2, 0, 4, 1, ...],      # 样本 1
    [4, 1, 0, 3, ...],      # 样本 2
    ...
])
```

---

## 🚀 性能优化

### 1. 使用 GPU
```bash
# 如果安装了 CUDA
python -c "import torch; print(torch.cuda.is_available())"  # True 表示可用
```

### 2. 减小音频窗口
```python
extractor = AudioFeatureExtractor(
    window_duration=0.5  # 从 1.0 秒减小到 0.5 秒
)
```

### 3. 并行处理特征提取
- 批处理音频文件而不是逐个处理

### 4. 减小模型复杂度
```python
trainer = PerceptualMLPTrainer(
    hidden_dim=8,        # 从 16 减小到 8
    batch_size=8,        # 增加批大小
)
```

---

## 📖 参考资源

### 论文
- Davidson, R. R., & Beaver, R. J. (1977). "On extending the Bradley-Terry model to accommodate ties"
- Bradley, R. A., & Terry, M. E. (1952). "Rank analysis of incomplete block designs"

### 工具文档
- PyTorch: https://pytorch.org/docs/
- Librosa: https://librosa.org/doc/latest/
- NumPy: https://numpy.org/doc/

---

## ❓ 常见问题

**Q: 我需要多少个样本?**
A: 最少 10-15 个，建议 20-30 个以获得稳健的 LOOCV 结果。

**Q: 相关系数为负数是什么意思?**
A: 表示预测与实际呈反向关系，通常表示模型不适合或特征选择不当。

**Q: 如何改进模型性能?**
A:
1. 增加更多特征 (MFCC, 零交叉率等)
2. 增加训练样本数量
3. 调整超参数 (hidden_dim, learning_rate)
4. 检查人类评估数据的质量

**Q: 可以只训练某个维度吗?**
A: 可以，使用 `train_single_dimension()` 方法。

---

**最后更新**: 2026年1月22日
