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

安装后直接运行主管道：
```python
from main_pipeline import SpatialAudioPerceptualSystem

# 初始化系统
system = SpatialAudioPerceptualSystem(
    audio_dir='./audio_samples',
    output_dir='./results',
    device='cuda'  # 或 'cpu'
)

# 端到端处理
system.fit_bt_models(comparison_data)
X_features = system.extract_audio_features(audio_files)
mlp_results = system.train_perceptual_mlp(X=X_features, Y=bt_scores)
system.save_results()
```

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
