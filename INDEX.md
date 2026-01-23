# 📖 项目文档索引

快速导航到相关文档和模块

---

## 🎯 我要做什么?

### 我是新手，想快速了解
👉 从这里开始: [`QUICK_START.md`](QUICK_START.md)
- 30 秒快速开始
- 三个核心模块简介
- 常见问题答疑

### 我想运行演示
👉 运行这个脚本: [`demo.py`](demo.py)
```bash
python demo.py
```

### 我想看代码示例
👉 查看这个文件: [`usage_examples.py`](usage_examples.py)
包含 5 个完整的实战示例

### 我需要详细的技术文档
👉 阅读这个: [`README.md`](README.md)
- 完整系统架构
- 详细 API 参考
- 算法说明

### 我想了解项目的完成情况
👉 查看这个: [`COMPLETION_CHECKLIST.md`](COMPLETION_CHECKLIST.md)
- 项目交付物清单
- 功能完成检查
- 文件统计

### 我想运行测试
👉 运行这个命令:
```bash
python -m unittest test_system.py
```

---

## 📂 文件导航

### 核心模块 (3 个)

| 文件 | 用途 | 大小 | 主要类 |
|------|------|------|--------|
| [`davidson_bt_model.py`](davidson_bt_model.py) | Task 1: BT 模型拟合 | 7.0 KB | `DavidsonBTExtended` |
| [`audio_features.py`](audio_features.py) | Task 2: 特征提取 | 9.8 KB | `AudioFeatureExtractor` |
| [`perceptual_mlp.py`](perceptual_mlp.py) | Task 3: MLP 回归 | 13 KB | `PerceptualMLP`, `PerceptualMLPTrainer` |

### 集成和工具 (3 个)

| 文件 | 用途 | 大小 |
|------|------|------|
| [`main_pipeline.py`](main_pipeline.py) | 完整工作流程集成 | 12 KB |
| [`data_utils.py`](data_utils.py) | 数据加载和管理 | 8.8 KB |
| [`config.py`](config.py) | 配置管理 | 2.3 KB |

### 演示和测试 (3 个)

| 文件 | 说明 | 运行方式 |
|------|------|---------|
| [`demo.py`](demo.py) | 系统演示 | `python demo.py` |
| [`usage_examples.py`](usage_examples.py) | 5 个使用示例 | `python usage_examples.py` |
| [`test_system.py`](test_system.py) | 19 个单元测试 | `python -m unittest test_system.py` |

### 文档 (5 个)

| 文件 | 内容 | 推荐对象 |
|------|------|---------|
| [`QUICK_START.md`](QUICK_START.md) | 30秒快速开始 | 新用户 |
| [`README.md`](README.md) | 完整技术文档 | 开发者 |
| [`PROJECT_SUMMARY.md`](PROJECT_SUMMARY.md) | 项目总结 | 项目经理 |
| [`COMPLETION_CHECKLIST.md`](COMPLETION_CHECKLIST.md) | 完成清单 | 验收审查 |
| `INDEX.md` | 本文件 - 文档索引 | 所有人 |

### 配置

| 文件 | 说明 |
|------|------|
| [`requirements.txt`](requirements.txt) | 依赖包列表 |
| [`__init__.py`](__init__.py) | 包初始化 |

---

## 🚀 常见任务

### 任务 1: 安装和验证环境
```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行演示验证
python demo.py

# 3. 运行测试
python -m unittest test_system.py
```
📖 相关: [`QUICK_START.md`](QUICK_START.md)

### 任务 2: 使用 Davidson-BT 模型
**文件**: [`davidson_bt_model.py`](davidson_bt_model.py)

```python
from davidson_bt_model import DavidsonBTExtended
import numpy as np

# 创建模型
model = DavidsonBTExtended(n_items=24)

# 拟合
beta_scores, alpha = model.fit(win_matrix, lose_matrix, tie_matrix)

# 预测
p_i, p_tie, p_j = model.predict_probabilities(0, 1)
```
📖 相关: [`usage_examples.py`](usage_examples.py) 示例 1

### 任务 3: 提取音频特征
**文件**: [`audio_features.py`](audio_features.py)

```python
from audio_features import AudioFeatureExtractor

# 初始化
extractor = AudioFeatureExtractor(sr=44100)

# 批处理
feature_matrix = extractor.extract_batch(audio_files)
```
📖 相关: [`usage_examples.py`](usage_examples.py) 示例 3

### 任务 4: 训练 MLP 模型
**文件**: [`perceptual_mlp.py`](perceptual_mlp.py)

```python
from perceptual_mlp import PerceptualMLPTrainer

# 创建训练器
trainer = PerceptualMLPTrainer(
    input_dim=8,
    hidden_dim=16,
    max_epochs=500
)

# LOOCV 训练
results = trainer.train_loocv(X_features, Y_bt_scores)
```
📖 相关: [`usage_examples.py`](usage_examples.py) 示例 1, 5

### 任务 5: 使用完整管道
**文件**: [`main_pipeline.py`](main_pipeline.py)

```python
from main_pipeline import SpatialAudioPerceptualSystem

# 初始化
system = SpatialAudioPerceptualSystem(
    audio_dir='./audio_samples',
    output_dir='./results'
)

# 拟合 BT 模型
bt_results = system.fit_bt_models(comparison_data)

# 提取特征
X = system.extract_audio_features(audio_files)

# 训练 MLP
mlp_results = system.train_perceptual_mlp(X, Y_bt)

# 保存结果
system.save_results()
```

---

## 🎓 学习路径

### 初级用户路径
1. 阅读 [`QUICK_START.md`](QUICK_START.md) (5 分钟)
2. 运行 [`demo.py`](demo.py) (2 分钟)
3. 查看 [`usage_examples.py`](usage_examples.py) (10 分钟)

### 中级用户路径
1. 阅读 [`README.md`](README.md) (20 分钟)
2. 研究核心模块源代码 (30 分钟)
3. 修改 [`usage_examples.py`](usage_examples.py) 中的示例 (30 分钟)

### 高级用户路径
1. 深入阅读所有核心模块
2. 扩展功能 (添加新特征等)
3. 针对您的数据进行优化

---

## 🔧 API 速查

### Davidson-BT 模型
**类**: `DavidsonBTExtended` (在 [`davidson_bt_model.py`](davidson_bt_model.py))

```python
# 初始化
model = DavidsonBTExtended(n_items=24, learning_rate=0.01)

# 主要方法
beta_scores, alpha = model.fit(win_matrix, lose_matrix, tie_matrix)
p_i, p_tie, p_j = model.predict_probabilities(i, j)
```

### 音频特征提取
**类**: `AudioFeatureExtractor` (在 [`audio_features.py`](audio_features.py))

```python
# 初始化
extractor = AudioFeatureExtractor(sr=44100, window_duration=1.0)

# 主要方法
features_dict = extractor.extract_features('audio.wav')
feature_matrix = extractor.extract_batch(audio_files)
```

### 感知 MLP
**类**: `PerceptualMLPTrainer` (在 [`perceptual_mlp.py`](perceptual_mlp.py))

```python
# 初始化
trainer = PerceptualMLPTrainer(input_dim=8, hidden_dim=16)

# 主要方法
results = trainer.train_loocv(X, Y)
results_dim = trainer.train_single_dimension(X, Y, dimension_idx=0)
```

---

## 📊 12 个感知维度速览

| # | 维度 | 分类 |
|----|------|------|
| 1-4 | Brightness, Fullness, Clarity, Spectral Balance | 音质 |
| 5-8 | Localization Precision, Movement, Width, Depth | 定位 |
| 9-12 | Envelopment, Externalization, Rev Quality, Rev Energy | 空间感 |

详见: [`README.md`](README.md) → 主观感知维度

---

## 💾 数据格式参考

### 输入: 比较矩阵
```python
# (n_items, n_items) 矩阵
# (i, j) 单元格 = 样本 i 在该比较中对样本 j 的结果
win_matrix   # i 胜过 j 的次数
lose_matrix  # i 输给 j 的次数
tie_matrix   # i 与 j 平局的次数
```

### 输出: 特征矩阵
```python
# (n_samples, 8) 矩阵
# 列: iacc_mean, iacc_std, ild_mean, ild_std, 
#     spec_centroid_mean, spec_centroid_std,
#     spec_flatness_mean, spec_flatness_std
```

详见: [`QUICK_START.md`](QUICK_START.md) → 关键参数

---

## ❓ 常见问题

**Q: 从哪里开始?**
A: 👉 [`QUICK_START.md`](QUICK_START.md)

**Q: 如何运行演示?**
A: `python demo.py`

**Q: 如何获取更多示例?**
A: 👉 [`usage_examples.py`](usage_examples.py)

**Q: API 文档在哪?**
A: 👉 [`README.md`](README.md)

**Q: 有没有测试?**
A: `python -m unittest test_system.py`

**Q: 项目是否完成?**
A: 👉 [`COMPLETION_CHECKLIST.md`](COMPLETION_CHECKLIST.md)

---

## 📞 快速参考

| 需求 | 文件 | 命令 |
|------|------|------|
| 快速开始 | `QUICK_START.md` | 阅读 |
| 运行演示 | `demo.py` | `python demo.py` |
| 查看示例 | `usage_examples.py` | `python usage_examples.py` |
| 运行测试 | `test_system.py` | `python -m unittest test_system.py` |
| 技术文档 | `README.md` | 阅读 |
| 完成检查 | `COMPLETION_CHECKLIST.md` | 阅读 |

---

## 🎉 项目概览

- ✅ **3 个核心模块** - 完整实现
- ✅ **3 个工具模块** - 数据和配置管理
- ✅ **3 个演示/测试** - 验证和学习
- ✅ **5 个文档** - 详尽说明
- ✅ **19 个测试** - 质量保证
- ✅ **5 个示例** - 实战应用

**总计**: 14 个文件, ~140 KB, 2000+ 行代码

---

**最后更新**: 2026年1月22日
