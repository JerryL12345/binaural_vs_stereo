# 空间音频感知建模系统 - 使用指南

## 快速开始

### 1. 准备数据文件

系统需要三类输入数据：

#### 1.1 音频文件目录
```
audio_samples/
├── sample_001.wav
├── sample_002.wav
├── sample_003.wav
└── ... (共24个或指定数量)
```

**要求：**
- 格式：WAV 文件
- 采样率：44.1 kHz 或 48 kHz
- 声道：双声道（立体声）或双耳
- 时长：推荐 2-10 秒

#### 1.2 配对比较数据 CSV 文件 (`comparison_data.csv`)

**这是唯一需要的用户输入数据文件。系统会自动计算 BT 分值。**
```csv
dimension,sample_i,sample_j,result
Brightness,0,1,win
Brightness,0,2,lose
Brightness,1,2,tie
Fullness/Thickness,0,1,win
...
```

**说明：**
- `dimension`: 12 个感知维度之一
  - Brightness (亮度)
  - Fullness/Thickness (饱满度)
  - Clarity (清晰度)
  - Spectral Balance (频谱平衡)
  - Localization Precision (定位精度)
  - Movement Continuity (运动连续性)
  - Source Width (声源宽度)
  - Source Depth (声源深度)
  - Envelopment/Immersion (包围感)
  - Externalization (外化感)
  - Reverberation Quality (混响质量)
  - Spatial Depth (空间深度)

- `sample_i`, `sample_j`: 样本索引 (0-based)
- `result`: 比较结果 (`win`, `lose`, `tie`)

---

## 系统工作流

系统自动执行以下处理流程：

1. **BT 模型拟合**：从配对比较数据计算各维度的 Bradley-Terry 主观分值
2. **特征提取**：从音频文件提取 12 维客观心理声学特征
3. **MLP 训练**：拟合特征到主观分值的非线性映射关系

---

## 运行系统

### 基础用法

```bash
python main_pipeline.py \
  --audio-dir ./audio_samples \
  --comparison-file ./data/comparison_data.csv
```

### 完整参数

```bash
python main_pipeline.py \
  --audio-dir ./audio_samples \
  --comparison-file ./data/comparison_data.csv \
  --output-dir ./results \
  --use-v2-features \
  --device cpu \
  --sample-count 24
```

### 参数说明

| 参数 | 类型 | 必需 | 默认值 | 说明 |
|-----|------|------|-------|------|
| `--audio-dir` | str | ✅ | - | 音频文件目录 |
| `--comparison-file` | str | ✅ | - | 配对比较数据 CSV 文件 |
| `--output-dir` | str | ❌ | `./results` | 结果输出目录 |
| `--use-v2-features` | flag | ❌ | True | 使用 v2 心理声学特征 |
| `--device` | str | ❌ | `cpu` | 计算设备 (`cpu` 或 `cuda`) |
| `--sample-count` | int | ❌ | 24 | 音频样本数量 |

---

## 输出文件

系统运行完成后，在输出目录中生成：

### 结果数据文件

```
results/
├── bt_scores_*.csv          # 各维度的 BT 分值
├── feature_matrix.npy       # 提取的客观特征
├── feature_names.csv        # 特征名称
├── mlp_predictions.npy      # MLP 预测值
├── mlp_results_summary.csv  # 性能摘要
└── mlp_summary.json         # 摘要统计
```

### 可视化图表

```
results/figures/
├── bt_scores_comparison.pdf           # BT 分值对比
├── feature_correlation_heatmap.pdf    # 特征相关性热力图
├── feature_distributions.pdf          # 特征分布图
├── prediction_grid.pdf                # 预测网格 (4×3)
├── prediction_accuracy.pdf            # 预测精度散点图
├── dimension_performance.pdf          # 维度性能条形图
└── summary_results.pdf                # 综合结果图
```

---

## 数据格式详细说明

### 配对比较 CSV 完整示例

```csv
dimension,sample_i,sample_j,result
Brightness,0,1,win
Brightness,0,2,lose
Brightness,1,2,tie
Brightness,1,3,win
Brightness,2,3,lose
Fullness/Thickness,0,1,win
Fullness/Thickness,0,2,tie
Fullness/Thickness,1,2,lose
...
```

**注意：**
- 对于每个 (i, j) 对，只需录入一个方向的比较
- win/lose 是相对于 sample_i 的结果
- 系统会自动构建完整的矩阵和计算 BT 分值

---

## 常见问题

### Q: 如何处理不同数量的样本？
A: 使用 `--sample-count` 参数指定样本数量，但必须与 CSV 文件中的行数一致。

### Q: 可以使用单声道音频吗？
A: 系统针对立体声/双耳音频优化。单声道会被复制到两个声道进行处理。

### Q: GPU 加速有多大效果？
A: 对于 24 个样本的小规模数据集，CPU 通常足够。GPU 主要在大规模数据集上体现优势。

### Q: 特征提取会保存吗？
A: 会。所有提取的特征保存在 `feature_matrix.npy`，特征名称在 `feature_names.csv`。

### Q: 能否自定义隐藏层维度或学习率？
A: 目前这些参数在代码中硬编码。需要修改 `main_pipeline.py` 中的调用参数。

---

## 输出解释

### BT 分值 (bt_scores_*.csv)
- Bradley-Terry 模型拟合的相对分值
- 范围：0-100
- 用于定量表征不同样本在每个维度上的相对优劣

### 特征矩阵 (feature_matrix.npy)
- 客观音频特征：IACC、ILD、频谱等
- 尺寸：(n_samples, n_features)
- 用于 MLP 输入

### MLP 预测值 (mlp_predictions.npy)
- 神经网络的预测感知分值
- 尺寸：(n_samples, 12)
- 与 BT 分值对比以评估模型性能

### 性能指标 (mlp_results_summary.csv)
- 每个维度的 Pearson 相关系数
- 每个维度的 RMSE
- 用于评估模型对每个感知维度的预测准确性

---

## 系统架构概览

```
输入数据
  ↓
[配对比较 CSV] → Davidson-BT 模型 → 主观分值向量 (Y)
  ↓
[音频文件] → 特征提取 (v1/v2) → 客观特征矩阵 (X)
  ↓
          合并处理
               ↓
[Y, X] → MLP 训练 (LOOCV) → 预测值 & 性能指标
  ↓
输出结果 (CSV + 可视化图表)
```

---

## 发表论文相关

所有生成的图表采用 AES 标准格式，可直接用于学术发表。

推荐参数配置：
- `--use-v2-features`: True (使用高精度特征)
- `--device`: cuda (如可用，加快计算)
- `--max-epochs`: 500 (已在代码中设置)

---

## 技术支持

如遇问题，请检查：
1. CSV 文件格式是否正确
2. 音频文件是否完整
3. 样本数量是否一致
4. 维度名称是否准确

