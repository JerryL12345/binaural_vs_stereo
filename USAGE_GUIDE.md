# 空间音频感知建模系统 - 使用指南 (V3.2.0)

## 快速开始

### 版本特性

本系统采用**维度级独立注意力机制 (V3.2.0)**：
- 每个主观维度独立学习63个客观特征的注意力权重
- 11个维度 × 63个特征 = 693个独立可学习参数
- 生成维度级特征重要性分析 (11×63矩阵)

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

## 系统工作流 (V3.2.0)

系统自动执行以下处理流程：

1. **BT 模型拟合**：从配对比较数据计算各维度的 Bradley-Terry 主观分值
2. **特征提取**：从音频文件提取 63 维客观音频特征
3. **维度级 MLP 训练**：
   - 每个维度独立训练注意力权重 (11个独立注意力层)
   - LOOCV交叉验证收集维度级注意力权重 (n_samples, 11, 63)
   - 生成维度级特征重要性矩阵 (11×63)
4. **可视化生成**：
   - 全局特征重要性 (跨维度平均)
   - 维度级特征重要性热力图 (11×20)
   - 11个独立维度的TOP-20特征排序图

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
  --device cpu \
  --sample-count 24
```

### 参数说明

| 参数 | 类型 | 必需 | 默认值 | 说明 |
|-----|------|------|-------|------|
| `--audio-dir` | str | ✅ | - | 音频文件目录 |
| `--comparison-file` | str | ✅ | - | 配对比较数据 CSV 文件 |
| `--output-dir` | str | ❌ | `./results` | 结果输出目录 |
| `--device` | str | ❌ | `cpu` | 计算设备 (`cpu` 或 `cuda`) |
| `--sample-count` | int | ❌ | 24 | 音频样本数量 |

---

## Python API 直接使用

除了命令行工具外，你也可以通过 Python API 直接调用系统各模块。以下展示常见的 API 使用方式。

### 核心模块导入

```python
import numpy as np
from audio_features import AudioFeatureExtractor
from davidson_bt_model import DavidsonBTExtended
from perceptual_mlp import PerceptualMLPTrainer, PerceptualMLP
```

### 1. 特征提取 API

#### 单个音频文件提取

```python
from audio_features import AudioFeatureExtractor

# 初始化提取器
extractor = AudioFeatureExtractor(sr=44100)

# 提取单个文件的特征
features_dict = extractor.extract('audio_samples/sample_001.wav')
# 返回字典，包含所有特征及其值

# 获取特征矩阵形式
features_array = np.array([features_dict[name] for name in extractor.feature_names])
print(f"特征数: {extractor.n_features}")  # 63 维
```

#### 批量提取（推荐）

```python
from pathlib import Path

# 获取所有音频文件
audio_dir = Path('./audio_samples')
audio_files = sorted(list(audio_dir.glob('*.wav')))

# 批量提取特征
X = extractor.extract_batch(audio_files)
# 返回: np.ndarray, shape (24, 63)

print(f"特征矩阵形状: {X.shape}")

# 查看特征名称
print("特征列表:")
for i, name in enumerate(extractor.feature_names):
    print(f"  {i}: {name}")
```

### 2. BT 模型 API

#### 从 CSV 数据构建比较矩阵

```python
import pandas as pd
from davidson_bt_model import DavidsonBTExtended

# 加载配对比较数据
df = pd.read_csv('./data/comparison_data.csv')

# 为指定维度构建比较矩阵
dimension = 'Brightness'
df_dim = df[df['dimension'] == dimension]

n_samples = 24
win_matrix = np.zeros((n_samples, n_samples))
lose_matrix = np.zeros((n_samples, n_samples))
tie_matrix = np.zeros((n_samples, n_samples))

# 填充矩阵
for _, row in df_dim.iterrows():
    i, j = int(row['sample_i']), int(row['sample_j'])
    if row['result'] == 'win':
        win_matrix[i, j] += 1
        lose_matrix[j, i] += 1
    elif row['result'] == 'lose':
        lose_matrix[i, j] += 1
        win_matrix[j, i] += 1
    elif row['result'] == 'tie':
        tie_matrix[i, j] += 1
        tie_matrix[j, i] += 1

# 拟合 BT 模型
model = DavidsonBTExtended(n_samples=n_samples)
bt_scores = model.fit(win_matrix, lose_matrix, tie_matrix)
# 返回: np.ndarray, shape (24,), 范围 [0, 100]

print(f"BT 分值: {bt_scores}")
```

#### 批量处理所有维度

```python
# 定义所有维度
dimensions = [
    'Brightness', 'Fullness/Thickness', 'Clarity', 'Spectral Balance',
    'Localization Precision', 'Movement Continuity', 'Source Width', 'Source Depth',
    'Envelopment/Immersion', 'Externalization', 'Reverberation Quality', 'Reverberation Energy'
]

# 为每个维度计算 BT 分值
Y_scores = []

for dim in dimensions:
    df_dim = df[df['dimension'] == dim]
    
    # 构建矩阵...（同上）
    win_matrix = np.zeros((n_samples, n_samples))
    lose_matrix = np.zeros((n_samples, n_samples))
    tie_matrix = np.zeros((n_samples, n_samples))
    
    for _, row in df_dim.iterrows():
        i, j = int(row['sample_i']), int(row['sample_j'])
        if row['result'] == 'win':
            win_matrix[i, j] += 1
            lose_matrix[j, i] += 1
        elif row['result'] == 'lose':
            lose_matrix[i, j] += 1
            win_matrix[j, i] += 1
        else:  # tie
            tie_matrix[i, j] += 1
            tie_matrix[j, i] += 1
    
    # 拟合
    model = DavidsonBTExtended(n_samples=n_samples)
    scores = model.fit(win_matrix, lose_matrix, tie_matrix)
    Y_scores.append(scores)
    print(f"{dim}: {scores[:5]}...")  # 显示前 5 个分值

# 合并为矩阵
Y = np.column_stack(Y_scores)
# shape: (24, 12) - 12 个维度的 BT 分值

print(f"主观分值矩阵形状: {Y.shape}")
```

### 3. MLP 训练 API

#### 初始化与基础训练

```python
from perceptual_mlp import PerceptualMLPTrainer

# 初始化训练器
trainer = PerceptualMLPTrainer(
    input_dim=X.shape[1],       # 特征维数 (63)
    hidden_dim=16,              # 隐层维数
    learning_rate=0.001,
    batch_size=4,
    max_epochs=500,
    device='cpu',
    verbose=True
)

# 进行 LOOCV 训练
results = trainer.train_loocv(X, Y)

# 查看结果
print(f"平均相关系数: {results['mean_correlation']:.4f}")
print(f"平均 RMSE: {results['mean_rmse']:.4f}")
print(f"类别推断: {results['categories_inferred']}")
```

#### 查看逐维度性能

```python
# 逐维度性能分析
print("\n逐维度性能:")
print("-" * 60)
for dim_idx, dim_name in enumerate(results['dimension_names']):
    r = results['correlations'][dim_idx]
    rmse = results['rmse'][dim_idx]
    print(f"{dim_name:30s}: r={r:7.4f}, RMSE={rmse:7.2f}")

# 获取预测值和实际值
predictions = results['predictions']  # (24, 12)
actual = results['actual']            # (24, 12)

# 对比前几个样本
print("\n预测值 vs 实际值:")
for i in range(min(3, len(predictions))):
    print(f"\n样本 {i}:")
    print(f"  实际: {actual[i]}")
    print(f"  预测: {predictions[i]}")
```

#### 有标签分类训练

```python
# 如果有分类信息（例如不同的录音方式），可以提供 categories 参数
categories = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, ...])  # 3 个类别

results_with_cat = trainer.train_loocv(X, Y, categories=categories)

print(f"类别推断: {results_with_cat['categories_inferred']}")  # False（使用的是提供的标签）
print(f"平均相关系数: {results_with_cat['mean_correlation']:.4f}")
```

### 4. 完整工作流示例

```python
import numpy as np
import pandas as pd
from pathlib import Path
from audio_features import AudioFeatureExtractor
from davidson_bt_model import DavidsonBTExtended
from perceptual_mlp import PerceptualMLPTrainer

print("=" * 70)
print("空间音频感知建模 - 完整 Python API 工作流")
print("=" * 70)

# ========== 第 1 步：特征提取 ==========
print("\n[1/4] 特征提取...")
audio_dir = Path('./audio_samples')
audio_files = sorted(list(audio_dir.glob('*.wav')))

extractor = AudioFeatureExtractor(sr=44100)
X = extractor.extract_batch(audio_files)
print(f"✅ 特征矩阵: {X.shape}")

# ========== 第 2 步：BT 模型 ==========
print("\n[2/4] BT 模型拟合...")
df = pd.read_csv('./data/comparison_data.csv')

dimensions = [
    'Brightness', 'Fullness/Thickness', 'Clarity', 'Spectral Balance',
    'Localization Precision', 'Movement Continuity', 'Source Width', 'Source Depth',
    'Envelopment/Immersion', 'Externalization', 'Reverberation Quality', 'Reverberation Energy'
]

Y_scores = []
for dim in dimensions:
    df_dim = df[df['dimension'] == dim]
    n_samples = len(audio_files)
    
    # 构建矩阵
    win_matrix = np.zeros((n_samples, n_samples))
    lose_matrix = np.zeros((n_samples, n_samples))
    tie_matrix = np.zeros((n_samples, n_samples))
    
    for _, row in df_dim.iterrows():
        i, j = int(row['sample_i']), int(row['sample_j'])
        if row['result'] == 'win':
            win_matrix[i, j] += 1
            lose_matrix[j, i] += 1
        elif row['result'] == 'lose':
            lose_matrix[i, j] += 1
            win_matrix[j, i] += 1
        else:
            tie_matrix[i, j] += 1
            tie_matrix[j, i] += 1
    
    model = DavidsonBTExtended(n_samples=n_samples)
    scores = model.fit(win_matrix, lose_matrix, tie_matrix)
    Y_scores.append(scores)

Y = np.column_stack(Y_scores)
print(f"✅ 主观分值矩阵: {Y.shape}")

# ========== 第 3 步：MLP 训练 ==========
print("\n[3/4] MLP 训练...")
trainer = PerceptualMLPTrainer(
    input_dim=X.shape[1],
    hidden_dim=16,
    device='cpu'
)

results = trainer.train_loocv(X, Y)
print(f"✅ 平均相关系数: {results['mean_correlation']:.4f}")
print(f"✅ 平均 RMSE: {results['mean_rmse']:.4f}")

# ========== 第 4 步：结果分析 ==========
print("\n[4/4] 性能分析...")
print("-" * 70)
for dim_idx, dim_name in enumerate(results['dimension_names']):
    r = results['correlations'][dim_idx]
    rmse = results['rmse'][dim_idx]
    print(f"{dim_name:30s}: r={r:7.4f}  RMSE={rmse:7.2f}")

print("\n✅ 完整工作流执行完成!")
```

### 5. 结果保存

```python
# 保存特征矩阵
np.save('features.npy', X)
np.save('predictions.npy', results['predictions'])
np.save('actual.npy', results['actual'])

# 保存为 CSV
import pandas as pd

# 特征
feature_df = pd.DataFrame(X, columns=extractor.feature_names)
feature_df.to_csv('features.csv', index=False)

# 性能指标
perf_df = pd.DataFrame({
    'dimension': results['dimension_names'],
    'correlation': results['correlations'],
    'rmse': results['rmse']
})
perf_df.to_csv('performance.csv', index=False)

print("✅ 结果已保存")
```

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
[音频文件] → 特征提取 (63维) → 客观特征矩阵 (X)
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
- `--device`: cuda (如可用，加快计算)
- `--max-epochs`: 500 (已在代码中设置)

---

## 技术支持

如遇问题，请检查：
1. CSV 文件格式是否正确
2. 音频文件是否完整
3. 样本数量是否一致
4. 维度名称是否准确

