# 空间音频感知建模系统

用于比较双耳渲染(Binaural)与立体声渲染(Stereo)感知差异的可解释建模框架。

当前仓库已统一为以下主线：
- 三分法主观计分：win=1, tie=0, lose=-1
- 成对差分建模：Delta_X = X_binaural - X_stereo，Delta_Y 为主观偏好增量
- 11 个感知维度回归任务（非分类任务）
- Attention MLP + Pair-level LOOCV

## 核心流程

1. 主观数据处理（数据处理脚本）
- 文件：process_three_point_scores.py
- 输入：配对比较 CSV（dimension, sample_i, sample_j, result）
- 规则：win=1 / tie=0 / lose=-1
- 输出：0-100 三分法 BT 分数与统计图

2. 客观特征提取（特征提取脚本）
- 文件：audio_features.py
- 输入：双声道音频
- 流程：全局 A-加权 -> 分带 -> 双耳/频谱/心理声学特征
- 输出：71 维特征向量（每个音频样本）

3. 模型训练与评估（模型训练脚本）
- 文件：pairwise_differential_mlp.py
- 输入：Delta_X, Delta_Y
- 训练：Pair-level LOOCV
- 损失：HuberLoss
- 指标：r, RMSE, MAE, Sign Accuracy

## 11 个感知维度

- Brightness
- Fullness/Thickness
- Clarity
- Spectral Balance
- Localization Precision
- Source Width
- Source Depth
- Envelopment/Immersion
- Externalization
- Reverberation Quality
- Reverberation Energy

## 特征概览（audio_features.py）

当前特征总数：71

- 基础双耳线索：12
- 分带特征：16
- 早晚期特征：4
- 频谱与中侧特征：12
- 心理声学分带特征：20
- 其他统计特征：7

分带定义：
- Band 0: 20-200 Hz
- Band 1: 200-1500 Hz
- Band 2: 1500-4000 Hz
- Band 3: 4000-20000 Hz

## 仓库主要文件

- main_pipeline.py：端到端主流程
- process_three_point_scores.py：中文三分法计分与可视化
- process_three_point_scores_en.py：英文版三分法计分
- audio_features.py：统一特征提取器
- perceptual_mlp.py：Attention MLP 结构与维度路由
- pairwise_differential_mlp.py：成对差分训练器
- visualization.py：结果可视化
- app_flask.py：Flask Web UI
- app_streamlit.py：Streamlit Web UI

## 快速开始

### 1) 安装依赖

```bash
pip install -r requirements.txt
```

### 2) 主观三分法计分

```bash
python process_three_point_scores.py --csv_dir 信度筛选表格 --output_dir three_point_scores_output
```

### 3) 端到端训练（推荐）

```bash
python main_pipeline.py
```

### 4) Web 界面（可选）

Flask:
```bash
python app_flask.py
```

Streamlit:
```bash
streamlit run app_streamlit.py
```

## 许可证

MIT License
