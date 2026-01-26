# v2.1.0 - 统一特征提取架构

## 🎉 主要更新

### ✨ 新特性
- **统一特征提取**：整合为 63 维单一提取器（删除 v1/v2 分支）
- **分类支持**：MLP 训练支持有标签/无标签 KMeans 聚类
- **新增文档**：`FEATURES.md`（60+ 特征详细说明）、`INSTALL.md`（安装指南）
- **API 指南**：`USAGE_GUIDE.md` 新增完整 Python API 使用示例

### 🔧 改进
- 简化 `main_pipeline.py`（移除 v2 分支判断）
- 更新所有文档，修正过时参数
- 优化代码结构和内存使用

### ⚠️ Breaking Changes
- **移除** `--use-v2-features` 参数（统一使用 63 维特征）
- **删除** `audio_features_v2.py` 文件（功能已整合）

## 📊 技术规格
- **特征**: 63 维（12 基础 + 16 频带 + 4 早晚期 + 12 频谱 + 12 心理声学 + 7 统计）
- **感知**: 12 维（音质 4 + 定位 4 + 空间感 4）
- **分类**: 支持有标签训练和 KMeans 自动聚类

## 📦 下载

选择适合你系统的发布包：

- **Linux/macOS**: `binaural_vs_stereo-v2.1.0.tar.gz` (7.9 MB)
- **Windows**: `binaural_vs_stereo-v2.1.0.zip` (7.9 MB)
- **校验和**: `binaural_vs_stereo-v2.1.0.sha256`

### 包含内容
- ✅ 所有源代码（6 个 Python 模块）
- ✅ 完整文档（README, FEATURES, USAGE_GUIDE, INSTALL）
- ✅ 示例数据（24 个音频样本 + 配对比较数据）
- ✅ 依赖列表（requirements.txt）
- ✅ MIT License

## 🚀 快速开始

```bash
# 1. 解压
tar -xzf binaural_vs_stereo-v2.1.0.tar.gz  # Linux/macOS
# 或解压 zip 文件 (Windows)

# 2. 安装依赖
cd binaural_vs_stereo-v2.1.0
pip install -r requirements.txt

# 3. 运行示例
python main_pipeline.py \
  --audio-dir ./audio_samples \
  --comparison-file ./data/comparison_data.csv \
  --output-dir ./results
```

详细说明见 `INSTALL.md`

## 📚 文档
- **README.md** - 项目概述
- **FEATURES.md** - 特征详细说明（含数学公式）
- **USAGE_GUIDE.md** - 使用指南（命令行 + Python API）
- **INSTALL.md** - 安装步骤

## 🔐 校验和 (SHA256)
```
5eb5a977063aba873e3988438e3832e0f34d428bc9041ad2cfd2c91529687bc6  binaural_vs_stereo-v2.1.0.tar.gz
5669d2c896842138a3666f0d982931bd6074f55957a2787cf01b5dd55c1eecfe  binaural_vs_stereo-v2.1.0.zip
```

验证方法：
```bash
shasum -a 256 -c binaural_vs_stereo-v2.1.0.sha256
```

## 📝 完整更新日志
详见 `RELEASE_NOTES_v2.1.0.md`（包含在发布包中）

---

**依赖要求**: Python ≥ 3.8, PyTorch ≥ 1.10, librosa, scikit-learn

**许可证**: MIT License
