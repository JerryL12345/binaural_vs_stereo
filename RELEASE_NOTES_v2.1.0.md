# Release Notes - v2.1.0

**发布日期**: 2026-01-27

## 🎉 主要更新

### ✨ 新特性

#### 1. 统一特征提取架构
- **整合 v1/v2**：将 `AudioFeatureExtractor` 统一为单一类，提取 63 维特征
- **删除冗余代码**：移除 `audio_features_v2.py`，所有功能整合到主类
- **简化接口**：无需再选择特征版本，默认使用最优配置

#### 2. 分类支持
- **有标签训练**：`PerceptualMLPTrainer` 支持提供类别标签
- **无标签聚类**：自动使用 KMeans（k=3）进行样本聚类
- **灵活配置**：可选择是否使用分类信息增强模型

#### 3. 全新文档
- **FEATURES.md**：新增 60+ 特征的详细说明，包含数学公式
- **Python API 指南**：`USAGE_GUIDE.md` 新增完整的 API 使用示例
- **安装指南**：`INSTALL.md` 提供详细的安装步骤

### 🔧 改进

#### 代码优化
- 简化 `main_pipeline.py`（移除 v2 分支判断）
- 统一特征命名规范
- 优化内存使用和计算效率

#### 文档完善
- 更新 `README.md`（新增特征说明章节）
- 更新 `USAGE_GUIDE.md`（新增 API 使用示例）
- 修正所有过时参数引用

### ⚠️ Breaking Changes

#### 命令行参数
- **移除**: `--use-v2-features` 参数
  - 原因：现在统一使用 63 维特征，无需选择版本
  - 迁移：直接删除该参数即可

#### 文件结构
- **删除**: `audio_features_v2.py`
  - 原因：功能已整合到 `audio_features.py`
  - 迁移：直接使用 `AudioFeatureExtractor` 类

## 📊 技术规格

### 特征维度：63 维
| 类别 | 维度 | 说明 |
|------|------|------|
| 基础双耳线索 | 12 | IACC, ILD, MSC, ITD 统计量 |
| 频带特征 | 16 | 4 频段 × 4 类型 |
| 早晚期特征 | 4 | 能量比、晚期 IACC、衰减 |
| 频谱特征 | 12 | 质心、平坦度、Mid-Side、包络 |
| 心理声学 | 12 | A-加权分频特征 |
| 统计特征 | 7 | RMS、扩散度、相干性 |

### 感知维度：12 维
- **音质** (4)：Brightness, Fullness/Thickness, Clarity, Spectral Balance
- **定位** (4)：Localization Precision, Movement Continuity, Source Width, Source Depth
- **空间感** (4)：Envelopment/Immersion, Externalization, Reverberation Quality, Spatial Depth

### 分类功能
- 支持有标签训练（用户提供类别）
- 支持无标签 KMeans 自动聚类（默认 k=3）
- 类别特征自动 One-Hot 编码

## 📦 发布包内容

### 包含文件
```
binaural_vs_stereo-v2.1.0/
├── audio_features.py          # 统一特征提取器（63维）
├── davidson_bt_model.py        # Davidson-BT 模型
├── perceptual_mlp.py          # MLP 模型（含分类支持）
├── main_pipeline.py           # 主管道
├── visualization.py           # 可视化工具
├── generate_example_data.py   # 示例数据生成
├── README.md                  # 项目说明
├── FEATURES.md                # 特征详细说明
├── USAGE_GUIDE.md             # 使用指南
├── INSTALL.md                 # 安装指南
├── requirements.txt           # 依赖列表
├── pyproject.toml             # 项目配置
├── LICENSE                    # 许可证
├── audio_samples/             # 示例音频（24个）
└── data/
    └── comparison_data.csv    # 示例配对比较数据
```

### 依赖要求
- Python ≥ 3.8
- NumPy, SciPy, Pandas
- PyTorch ≥ 1.10
- librosa, soundfile
- scikit-learn
- matplotlib, seaborn

## 🚀 快速开始

### 1. 下载与解压
```bash
# Linux/macOS
tar -xzf binaural_vs_stereo-v2.1.0.tar.gz
cd binaural_vs_stereo-v2.1.0

# Windows: 右键解压 zip 文件
```

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

### 3. 运行示例
```bash
python main_pipeline.py \
  --audio-dir ./audio_samples \
  --comparison-file ./data/comparison_data.csv \
  --output-dir ./results
```

## 📚 文档

- **完整文档**: 见仓库 [Wiki](https://github.com/JerryL12345/binaural_vs_stereo/wiki)
- **API 文档**: 见 `USAGE_GUIDE.md`
- **特征说明**: 见 `FEATURES.md`

## 🐛 已知问题

无

## 🔜 未来计划

- [ ] 支持更多音频格式（MP3, FLAC）
- [ ] 提供预训练模型
- [ ] Web UI 界面
- [ ] Docker 容器化部署

## 📧 反馈与支持

- **Issues**: https://github.com/JerryL12345/binaural_vs_stereo/issues
- **Discussions**: https://github.com/JerryL12345/binaural_vs_stereo/discussions

## 🙏 致谢

感谢所有贡献者和使用者的反馈！

---

**完整更新日志**: https://github.com/JerryL12345/binaural_vs_stereo/compare/v2.0.2...v2.1.0
