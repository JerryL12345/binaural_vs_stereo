# Release v1.0.0

## 🎉 首次正式发布

空间音频感知建模系统首个稳定版本发布！

## ✨ 核心功能

### 🔬 统计建模
- **Davidson-BT 扩展模型**：支持胜/负/平三元结果的配对比较分析
- **极大似然估计**：PyTorch 实现的高效参数优化
- **感知分值提取**：将主观评估转换为 0-100 分值

### 🎵 音频特征提取
- **双耳线索**：IACC（互相关系数）、ILD（电平差）
- **频谱特征**：频谱质心、频谱平坦度
- **GPU 加速**：支持 CUDA 并行计算（3-5倍速度提升）
- **批处理优化**：自动化特征向量化提取

### 🤖 感知回归模型
- **轻量级 MLP**：单隐层神经网络（8→16→12）
- **12 维度预测**：覆盖音质、定位、空间感三大类
- **严格验证**：LOOCV 交叉验证避免数据泄露
- **性能评估**：Pearson 相关系数 + RMSE

### 📊 可视化系统
- **AES 论文级图表**：专业出版标准
- **4×3 网格展示**：12 维度预测散点图
- **性能对比图**：BT 分值对比、相关性柱状图

## 📦 安装方式

### 方式 1：从 GitHub Release 直接安装（推荐）
```bash
pip install https://github.com/JerryL12345/binaural_vs_stereo/releases/download/v1.0.0/spatial_audio_perceptual_modeling-1.0.0-py3-none-any.whl
```

### 方式 2：下载后本地安装 - Wheel
从 [Release 页面](https://github.com/JerryL12345/binaural_vs_stereo/releases/tag/v1.0.0) 下载 `.whl` 文件后：
```bash
pip install spatial_audio_perceptual_modeling-1.0.0-py3-none-any.whl
```

### 方式 3：下载后本地安装 - Source Distribution
从 [Release 页面](https://github.com/JerryL12345/binaural_vs_stereo/releases/tag/v1.0.0) 下载 `.tar.gz` 文件后：
```bash
pip install spatial_audio_perceptual_modeling-1.0.0.tar.gz
```

## 🚀 快速开始

### 使用自己的数据（完整流程）

**1. 准备配对比较数据**

创建一个 JSON 文件 `comparison_data.json`，包含每个维度的胜/负/平矩阵：

```json
{
  "Brightness": {
    "win":  [[0, 4, 2], [1, 0, 3], [2, 1, 0]],
    "lose": [[0, 1, 2], [4, 0, 1], [2, 3, 0]],
    "tie":  [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
  },
  "Clarity": {
    "win": [[0, 3, 1], ...],
    "lose": [[0, 2, 3], ...],
    "tie": [[0, 0, 1], ...]
  }
  // ... 其余 10 个维度
}
```

**矩阵说明**：
- `win[i][j]`：样本 i 优于样本 j 的次数
- `lose[i][j]`：样本 i 劣于样本 j 的次数  
- `tie[i][j]`：样本 i 与 j 相当的次数

**2. 准备音频文件**

将音频文件（WAV 格式，44.1kHz 推荐）按顺序放置，确保文件顺序与矩阵行/列索引一致：

```
audio_samples/
├── sample_0.wav  # 对应矩阵索引 0
├── sample_1.wav  # 对应矩阵索引 1
├── sample_2.wav  # 对应矩阵索引 2
└── ...
```

**3. 运行完整程序**

```python
import json
import numpy as np
from main_pipeline import SpatialAudioPerceptualSystem

# 读取配对比较数据
with open('comparison_data.json', 'r') as f:
    comparison_data = json.load(f)

# 音频文件列表（顺序必须与矩阵对应）
audio_files = [
    'audio_samples/sample_0.wav',
    'audio_samples/sample_1.wav',
    'audio_samples/sample_2.wav',
    # ... 更多文件
]

# 初始化系统
system = SpatialAudioPerceptualSystem(
    audio_dir='./audio_samples',
    output_dir='./results',
    device='cuda'  # GPU 加速，或 'cpu'
)

# 第一步：拟合 Davidson-BT 模型
print("📊 步骤 1/3: 拟合 BT 模型...")
bt_results = system.fit_bt_models(comparison_data)

# 第二步：提取音频特征
print("🎵 步骤 2/3: 提取音频特征...")
X_features = system.extract_audio_features(audio_files)

# 第三步：训练感知 MLP（LOOCV）
print("🤖 步骤 3/3: 训练感知回归模型...")
Y_bt = np.stack([
    bt_results[dim]['beta_scores'] for dim in bt_results.keys()
], axis=1)

mlp_results = system.train_perceptual_mlp(
    X=X_features,
    Y=Y_bt,
    hidden_dim=16,
    learning_rate=1e-3,
    max_epochs=500
)

# 保存结果
system.save_results()
system.generate_publication_figures(
    predictions=mlp_results['joint']['predictions'],
    actuals=mlp_results['joint']['actual'],
    correlations=mlp_results['joint']['correlations'],
    rmse_values=mlp_results['joint']['rmse']
)

print(f"✅ 完成！结果保存在 {system.output_dir}")
print(f"📈 平均相关性: {mlp_results['joint']['correlations'].mean():.3f}")
```

**4. 查看结果**

结果保存在 `./results/` 目录：
- `bt_scores_*.csv` - 每个维度的感知分值
- `feature_matrix.npy` - 提取的音频特征
- `mlp_predictions.npy` - MLP 预测结果
- `figures/` - 可视化图表

## 📋 系统要求

- **Python**: ≥ 3.8
- **依赖包**：
  - PyTorch ≥ 2.0.0
  - Librosa ≥ 0.10.0
  - NumPy ≥ 1.24.0
  - Scikit-learn ≥ 1.3.0
  - Matplotlib ≥ 3.7.0 / Seaborn ≥ 0.12.0

## 📊 性能指标

- **处理速度**：GPU 加速下 ~3-5倍提升
- **预测准确度**：平均 Pearson r > 0.5（12 维度）
- **内存占用**：< 2GB（典型场景，N=24 样本）

## 🔬 学术应用

适用于：
- 空间音频技术评估（Dolby Atmos、MPEG-H 等）
- 主观-客观感知对应关系研究
- 听觉心理学实验数据分析
- 音频渲染算法性能对比

## 📚 文档与示例

- [完整文档](README.md)
- [快速开始指南](README.md#-快速开始-3-分钟)
- [使用自己的数据](README.md#-使用自己的数据详细指南)
- [API 参考](README.md#-核心算法与理论)

## 🐛 已知问题

无重大已知问题。如遇到问题请提交 [Issue](https://github.com/JerryL12345/binaural_vs_stereo/issues)。

## 📜 许可证

MIT License - 仅供学术研究使用

## 🙏 致谢

感谢所有为空间音频感知建模贡献的研究者和开发者。

---

**发布日期**: 2026年1月23日  
**作者**: Jiarui Liang  
**项目主页**: https://github.com/JerryL12345/binaural_vs_stereo
