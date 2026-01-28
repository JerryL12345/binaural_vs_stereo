# 🎯 注意力可视化功能说明 (V3.2.0)

## 概述

系统集成**维度级注意力可视化**功能，可以直观展示Attention MLP模型中每个主观维度对各个音频特征的重要性。基于维度级独立注意力权重机制，帮助理解模型如何做出预测决策。

### 维度级注意力机制 (V3.2.0)

- **11个独立注意力层**：每个主观维度独立学习63个特征的权重
- **693个参数**：11 × 63 = 693个可学习注意力权重
- **维度独立性**：相关性 < 0.01，证明各维度独立学习
- **特征多样性**：TOP-10特征仅14%重叠，展示维度特异性

---

## ✨ 新增功能

### 1. 自动生成注意力可视化
分析完成后自动生成以下文件：

#### 全局特征重要性（跨维度平均）
- **PDF格式** (`feature_importance.pdf`) - 高质量，适合论文和演示
- **PNG格式** (`feature_importance.png`) - 适合Web预览
- **CSV数据** (`example_feature_importance.csv`) - 原始数据，用于进一步分析

#### 维度级特征重要性 (V3.2.0 新增)
- **CSV矩阵** (`dimension_feature_importance.csv`) - 11×63 维度-特征权重矩阵
- **热力图** (`dimension_wise_importance_heatmap.pdf/png`) - 11×20 TOP特征热力图
- **独立图表** (11个) - 每个维度的TOP-20特征排序图

文件位置：
```
results/
├── figures/
│   ├── feature_importance.pdf         ← 全局特征重要性
│   ├── feature_importance.png
│   ├── dimension_wise_importance_heatmap.pdf  ← V3.2.0 新增
│   ├── dimension_wise_importance_heatmap.png
│   ├── dimension_wise_importance_dim00_Brightness.pdf
│   ├── dimension_wise_importance_dim01_Clarity.pdf
│   └── ... (11个维度图表)
├── example_feature_importance.csv
└── dimension_feature_importance.csv      ← V3.2.0 新增
```

### 2. Web界面集成
- **自动预览**: 分析完成后自动显示注意力可视化图表
- **独立下载**: 支持PDF、PNG格式单独下载
- **实时显示**: 在结果页面直接显示图表预览

### 3. API端点

#### 获取注意力可视化信息
```bash
GET /api/session/<session_id>/attention-viz
```

**响应示例 (V3.2.0)**:
```json
{
  "available": true,
  "description": "Feature importance based on attention weights from Attention MLP",
  "files": {
    "pdf": {
      "name": "feature_importance.pdf",
      "size": 23456,
      "download_url": "/api/session/abc123/download-figure/feature_importance.pdf"
    },
    "png": {
      "name": "feature_importance.png",
      "size": 242000,
      "download_url": "/api/session/abc123/download-figure/feature_importance.png",
      "preview_url": "/api/session/abc123/attention-preview"
    },
    "csv": {
      "name": "example_feature_importance.csv",
      "size": 2100,
      "download_url": "/api/session/abc123/download-results?format=zip"
    }
  },
  "dimension_files": {
    "csv": {
      "name": "dimension_feature_importance.csv",
      "size": 8192,
      "download_url": "/api/session/abc123/download-dimension-importance/csv"
    },
    "heatmap_pdf": {
      "name": "dimension_wise_importance_heatmap.pdf",
      "size": 45678,
      "download_url": "/api/session/abc123/download-dimension-importance/pdf"
    },
    "heatmap_png": {
      "name": "dimension_wise_importance_heatmap.png",
      "size": 320000,
      "preview_url": "/api/session/abc123/dimension-heatmap-preview"
    },
    "per_dimension_count": 11,
    "description": "维度级注意力机制：每个主观维度独立学习63个特征的注意力权重"
  }
}
```

#### 预览注意力可视化
```bash
GET /api/session/<session_id>/attention-preview
```
返回PNG图像，用于Web页面嵌入显示。

#### 下载单个文件
```bash
GET /api/session/<session_id>/download-figure/feature_importance.pdf
GET /api/session/<session_id>/download-figure/feature_importance.png
```

---

### 3. API端点

### 图表内容
- **Top 20特征**: 显示最重要的20个音频特征
- **注意力权重**: 横条长度表示特征重要性
- **渐变颜色**: 使用Viridis配色方案，直观展示重要性梯度
- **数值标注**: 每个特征旁标注具体权重值
- **网格线**: 便于读取具体数值

### 特征分类
特征重要性涵盖以下音频特征类别：
    "pdf": {
      "name": "feature_importance.pdf",
      "size": 23456,
      "download_url": "/api/session/abc123/download-feature-importance/pdf"
    },
    "png": {
      "name": "feature_importance.png",
      "size": 242000,
      "download_url": "/api/session/abc123/download-feature-importance/png",
      "preview_url": "/api/session/abc123/attention-preview"
    },
    "csv": {
      "name": "example_feature_importance.csv",
      "size": 2100,
      "download_url": "/api/session/abc123/download-results?format=zip"
    }
   - 滚动到"🎯 注意力可视化"部分
   - 查看图表预览
   - 点击下载按钮获取PDF或PNG

### 方法2: 通过API
GET /api/session/<session_id>/download-feature-importance/pdf
GET /api/session/<session_id>/download-feature-importance/png
import requests

SESSION_ID = "your_session_id"
BASE_URL = "http://localhost:5001"

# 1. 获取可视化信息
response = requests.get(f"{BASE_URL}/api/session/{SESSION_ID}/attention-viz")
viz_data = response.json()

if viz_data['available']:
    # 2. 下载PDF
    pdf_url = f"{BASE_URL}{viz_data['files']['pdf']['download_url']}"
### results/figures/ (新增注意力图)
8. **`feature_importance.pdf`** ← 注意力可视化（PDF）
9. **`feature_importance.png`** ← 注意力可视化（PNG）
    
### 方法3: 命令行下载
    png_url = f"{BASE_URL}{viz_data['files']['png']['download_url']}"
## 🔄 版本兼容性与旧会话迁移
    with open('feature_importance.png', 'wb') as f:
        f.write(png_response.content)
    

### 旧会话批量迁移
为历史会话生成/复制注意力可视化文件：

```bash
# 1) 预览将要做的变更（不写入）
python migrate_attention_files.py --dry-run --verbose

# 2) 实际执行批量迁移
python migrate_attention_files.py --verbose

# 3) 迁移单个会话
python migrate_attention_files.py --session-id <session_id> --verbose
```

说明：
- 若 `results/example_feature_importance.*` 存在，则复制到 `results/figures/feature_importance.*`
- 若 `results/feature_importance.csv` 存在（含 `feature_name, importance`），则自动生成PDF/PNG到 `figures/`
    print("✅ 注意力可视化已下载")
```

### 方法3: 命令行下载

```bash
SESSION_ID="your_session_id"

# 下载PDF
curl -O "http://localhost:5001/api/session/$SESSION_ID/download-figure/feature_importance.pdf"

# 下载PNG
curl -O "http://localhost:5001/api/session/$SESSION_ID/download-figure/feature_importance.png"
```

---

## 🔬 技术实现

### 后端改进

1. **visualization.py** - 新增 `plot_feature_importance_attention()` 方法
   - 自动生成PDF和PNG两种格式
   - 使用渐变颜色和网格优化可读性
   - 高DPI (150/300) 确保清晰度

2. **app_flask.py** - 集成注意力可视化生成
   - 分析完成后自动调用可视化函数
   - 新增两个API端点：`/attention-viz` 和 `/attention-preview`
   - 安全检查确保文件路径合法

3. **main_pipeline.py** - 使用统一的可视化系统
   - 特征重要性图保存到 `figures/` 文件夹
   - 与其他核心图表一起管理

### 前端改进

1. **static/app.js** - 新增 `displayAttentionVisualization()` 函数
   - 自动检测注意力可视化是否可用
   - 在结果页面嵌入图表预览
   - 提供独立的下载按钮

2. **自动刷新** - 分析完成后自动加载可视化

---

## 📊 文件清单更新

完整的分析结果现包含：

### results/figures/ (8个图表)
1. `bt_scores_comparison.pdf` (22KB)
2. `dimension_performance.pdf` (32KB)
3. `feature_correlation_heatmap.pdf` (27KB)
4. `feature_distributions.pdf` (43KB)
5. `prediction_accuracy.pdf` (32KB)
6. `prediction_grid.pdf` (32KB)
7. `summary_results.pdf` (68KB)
8. **`feature_importance.pdf` (23KB)** ← 新增
9. **`feature_importance.png` (242KB)** ← 新增

### results/ 根目录
- `example_feature_importance.csv` (2.1KB) - 特征重要性数据

**总计**: 10个可视化文件 (8 PDF + 2 额外格式)

---

## 🧪 测试

运行测试脚本验证功能：

```bash
# 1. 生成测试数据
python generate_example_data.py --n-samples 10 --output-dir test_data --audio-dir test_audio

# 2. 运行注意力可视化测试
python test_attention_viz.py
```

测试将验证：
- ✅ API端点正常响应
- ✅ 文件正确生成
- ✅ 下载功能正常
- ✅ 预览功能正常
- ✅ figures文件夹包含所有文件

---

## 💡 使用建议

### 学术研究
- 使用**PDF格式**放入论文中
- 引用CSV数据进行定量分析
- 对比不同条件下的特征重要性变化

### 模型解释
- 通过注意力权重理解模型决策
- 识别最关键的音频特征
- 验证特征工程的有效性

### 系统优化
- 分析哪些特征贡献最大
- 考虑移除不重要的特征以加速
- 针对性优化重要特征的提取

---

## 📞 常见问题

**Q: 为什么注意力可视化不显示？**
A: 只有当MLP训练成功且计算了feature_importance时才会生成。检查分析日志确认训练是否完成。

**Q: 能否自定义显示的特征数量？**
A: 默认显示Top 20。如需修改，在`visualization.py`中调整`top_k`参数。

**Q: CSV文件在哪里？**
A: 在`results/example_feature_importance.csv`，包含在完整结果ZIP包中。

**Q: 注意力权重如何计算？**
A: 来自Attention MLP模型的特征注意力层，在训练过程中自动学习。

---

## 🔄 版本兼容性

- ✅ 向后兼容：不影响现有API和功能
- ✅ 自动检测：如果没有注意力权重，不会报错
- ✅ 优雅降级：Web界面自动隐藏不可用的功能

---

**最后更新**: 2026-01-27  
**系统版本**: v2.2.0  
**新增功能**: 注意力可视化 (Feature Importance)
