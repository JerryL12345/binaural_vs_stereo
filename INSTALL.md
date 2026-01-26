# 安装与快速开始

## 📥 下载

从 [GitHub Releases](https://github.com/JerryL12345/binaural_vs_stereo/releases) 下载最新版本：

- **Linux/macOS**: `binaural_vs_stereo-v2.1.0.tar.gz`
- **Windows**: `binaural_vs_stereo-v2.1.0.zip`

## 📦 解压

### Linux/macOS
```bash
tar -xzf binaural_vs_stereo-v2.1.0.tar.gz
cd binaural_vs_stereo-v2.1.0
```

### Windows
右键点击 `binaural_vs_stereo-v2.1.0.zip` → 解压到当前文件夹

## 🔧 环境配置

### 1. Python 环境要求
- Python 3.8 或更高版本
- 推荐使用 Python 3.9 或 3.10

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

或使用 conda：

```bash
conda create -n spatial_audio python=3.10
conda activate spatial_audio
pip install -r requirements.txt
```

### 3. 验证安装

```bash
python -c "
from audio_features import AudioFeatureExtractor
from perceptual_mlp import PerceptualMLPTrainer
from davidson_bt_model import DavidsonBTExtended
print('✅ 所有模块加载成功！')
"
```

## 🚀 快速开始

### 命令行方式

```bash
python main_pipeline.py \
  --audio-dir ./audio_samples \
  --comparison-file ./data/comparison_data.csv \
  --output-dir ./results
```

### Python API 方式

```python
from audio_features import AudioFeatureExtractor
from davidson_bt_model import DavidsonBTExtended
from perceptual_mlp import PerceptualMLPTrainer

# 1. 提取特征
extractor = AudioFeatureExtractor(sr=44100)
X = extractor.extract_batch(['audio1.wav', 'audio2.wav'])

# 2. 训练模型（需要配对比较数据）
# 详见 USAGE_GUIDE.md
```

## 📚 文档

- **README.md** - 项目概述与功能介绍
- **USAGE_GUIDE.md** - 详细使用指南（命令行 + API）
- **FEATURES.md** - 63 维特征详细说明

## 🐛 常见问题

### Q: 提示缺少某个包
```bash
pip install <package_name>
```

### Q: CUDA 相关错误
如果不需要 GPU，使用 `--device cpu` 参数：
```bash
python main_pipeline.py --device cpu ...
```

### Q: 音频文件格式
支持 WAV 格式，推荐双声道 44.1kHz 或 48kHz

## 📧 支持

- GitHub Issues: https://github.com/JerryL12345/binaural_vs_stereo/issues
- 邮箱: [1429343846@qq.com]

## 📄 许可证

MIT License - 详见 LICENSE 文件
