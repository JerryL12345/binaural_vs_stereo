# 安装与快速开始 (V3.2.0)

## 📥 下载

从 [GitHub Releases](https://github.com/JerryL12345/binaural_vs_stereo/releases) 下载最新版本 **v3.2.0**：

- **Linux/macOS**: `binaural_vs_stereo-v3.2.0.tar.gz`
- **Windows**: `binaural_vs_stereo-v3.2.0.zip`

## 🆕 V3.2.0 更新说明

**维度级独立注意力机制**：
- 每个主观维度（11个）独立训练注意力权重
- 693个独立可学习参数 (11×63)
- 生成维度级特征重要性分析和可视化

## 📦 解压

### Linux/macOS
```bash
tar -xzf binaural_vs_stereo-v3.2.0.tar.gz
cd binaural_vs_stereo-v3.2.0
```

### Windows
右键点击 `binaural_vs_stereo-v3.2.0.zip` → 解压到当前文件夹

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

### Web UI 方式（推荐）⭐⭐⭐⭐⭐

#### 方式1：使用智能启动脚本（推荐）- 自动处理端口占用
```bash
# macOS/Linux
python start_flask.py

# Windows
python start_flask.py
```
**特点：** 自动检测端口5001是否被占用，智能选择处理方式

#### 方式2：使用交互式启动脚本
```bash
# macOS/Linux
./run_web_ui.sh
```

#### 方式3：直接启动Flask（需要手动管理端口）
```bash
python app_flask.py
# 访问 http://localhost:5001
```

#### 方式4：使用Streamlit（最简单）
```bash
streamlit run app_streamlit.py
# 自动打开 http://localhost:8501
```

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
