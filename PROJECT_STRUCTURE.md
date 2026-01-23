# 项目结构

## 核心模块（必需）

```
main_pipeline.py           主管道 & CLI 入口
davidson_bt_model.py       Davidson-BT 统计模型
audio_features.py          基础特征提取器
audio_features_v2.py       v2 心理声学特征提取器
perceptual_mlp.py          MLP 感知回归模型
visualization.py           AES 论文级可视化
```

## 配置文件（必需）

```
requirements.txt           Python 依赖
pyproject.toml            项目配置
LICENSE                   许可证
```

## 文档（推荐保留）

```
README.md                 项目概述 & 快速开始
USAGE_GUIDE.md            用户使用手册
RELEASE_NOTES.md          发布说明
```

## 辅助脚本（可选）

```
generate_example_data.py   生成示例测试数据
```

## 版本控制

```
.git/                     Git 仓库
.gitignore               Git 忽略规则
```

## 项目统计

- **核心代码**：120 KB（6 个 .py 模块）
- **文档**：~35 KB（3 个 .md 文件）
- **总大小**：~1.6 MB（含 .git 历史）
- **依赖**：PyTorch, librosa, scikit-learn, pandas, matplotlib

## 快速开始

```bash
# 生成示例数据
python generate_example_data.py --n-samples 24

# 运行分析
python main_pipeline.py \
  --audio-dir ./audio_samples \
  --comparison-file ./data/comparison_data.csv \
  --sample-count 24

# 查看结果
open results/figures/summary_results.pdf
```

## 运行时生成的目录

- `audio_samples/` - 音频文件（用户提供或示例数据）
- `data/` - 配对比较 CSV（用户提供）
- `results/` - 输出结果（自动生成）
