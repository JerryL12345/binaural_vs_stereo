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

创建 CSV 文件 `comparison_data.csv`：

```csv
dimension,sample_i,sample_j,result
Brightness,0,1,win
Brightness,0,2,lose
Brightness,1,2,tie
Fullness/Thickness,0,1,win
...
```

**2. 准备音频文件**

将音频文件（WAV 格式，44.1kHz 推荐）放在目录中：

```
audio_samples/
├── sample_001.wav
├── sample_002.wav
├── sample_003.wav
└── ... (共24个或指定数量)
```

**3. 运行完整程序**

```bash
python main_pipeline.py \
  --audio-dir ./audio_samples \
  --comparison-file ./data/comparison_data.csv \
  --sample-count 24 \
  --use-v2-features \
  --device cpu
```

或者使用 Python API：

```python
from main_pipeline import SpatialAudioPerceptualSystem

# 系统自动执行完整管道
# - 从配对比较 CSV 拟合 BT 模型计算感知分值
# - 提取音频特征
# - 训练 MLP 模型（LOOCV）
# - 生成发表级可视化结果

system = SpatialAudioPerceptualSystem(
    audio_dir='./audio_samples',
    output_dir='./results',
    device='cuda'  # GPU 加速，或 'cpu'
)

# 使用 main_pipeline.py 中的完整流程或手动调用：
# result = system.run_full_pipeline(
#     comparison_csv='./data/comparison_data.csv'
# )

print(f"✅ 完成！结果保存在 {system.output_dir}")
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
