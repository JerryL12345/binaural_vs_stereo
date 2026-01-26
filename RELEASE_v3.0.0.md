# Spatial Audio Perceptual Modeling v3.0.0 🎉

> **生产就绪版本** - 2026年1月27日

v3.0.0 是一个重大版本更新，引入了完整的 Web UI 界面，大幅优化了项目结构，提供更友好的用户体验。

---

## ✨ 主要更新

### 🌐 Web UI 界面（全新）

完整的 Flask Web 应用，告别命令行：

- **拖拽上传** - 音频文件和对比数据 CSV
- **可视化配置** - 直观的参数设置界面
- **实时进度** - 动态显示分析进度（0-100%）
- **结果展示** - 图表化展示 MLP 性能指标
- **多格式下载** - ZIP、RAR、tar.gz 三种格式

```bash
python app_flask.py
# 访问 http://localhost:5001
```

### 🔌 RESTful API

5+ 个标准化 API 端点，支持远程调用和自动化集成：

- `/api/session/create` - 创建分析会话
- `/api/session/{id}/upload-audio` - 上传音频
- `/api/session/{id}/run-analysis` - 启动分析
- `/api/session/{id}/results` - 获取结果
- `/api/session/{id}/download-results` - 下载结果

### 📊 特征重要性可视化

自动生成注意力权重可视化图表：

- **PDF 格式** (23KB) - 高质量矢量图，适合论文
- **PNG 格式** (242KB) - 位图，适合 Web 预览
- **CSV 数据** - 原始权重数据供进一步分析

显示 Top 20 最重要音频特征，使用 Viridis 渐变配色。

### 🔧 改进与优化

**热力图增强**
- 自适应图表大小
- 完整显示所有轴标签
- 更高分辨率（DPI 300）

**项目优化**
- 体积从 223MB 缩减到 27MB（**88% 缩减**）
- 删除过时文档和临时文件
- 优化依赖管理

**文档完善**
- 新增快速开始指南
- 新增注意力可视化说明
- 新增完整版本历史

---

## 📦 安装和使用

### 快速开始（推荐）⭐⭐⭐⭐⭐

```bash
# 1. 克隆仓库
git clone https://github.com/JerryL12345/binaural_vs_stereo.git
cd binaural_vs_stereo/code

# 2. 安装依赖
pip install -r requirements.txt

# 3. 启动 Web UI - 使用智能启动脚本（自动处理端口占用）
python start_flask.py

# 或直接启动（可能遇到端口占用问题）
python app_flask.py

# 4. 打开浏览器
# 访问 http://localhost:5001
```

**start_flask.py 的优势：**
- ✅ 自动检测5001端口是否被占用
- ✅ 端口占用时智能提示处理方案
- ✅ 支持自动终止占用进程或使用备用端口
- ✅ 跨平台兼容（Windows/macOS/Linux）

### 其他启动方式

#### Streamlit 方式（最简单）
```bash
streamlit run app_streamlit.py
# 自动打开 http://localhost:8501
```

#### 使用Shell脚本
```bash
# macOS/Linux
./run_web_ui.sh
```

### 命令行脚本（传统方式）

```bash
python main_pipeline.py \
    --audio-dir ./audio_samples \
    --comparison-data ./data/comparison_data.csv \
    --output-dir ./results \
    --device cpu
```

### Docker 部署

```bash
docker-compose up flask
# 访问 http://localhost:5001
```

---

## 📚 文档资源

- **[快速开始](QUICK_START_WEB_UI.md)** - 5 分钟上手指南
- **[使用指南](USAGE_GUIDE.md)** - 详细使用说明
- **[特征说明](FEATURES.md)** - 音频特征和模型
- **[Web UI 文档](WEB_UI_GUIDE.md)** - API 接口文档
- **[注意力可视化](ATTENTION_VIZ_GUIDE.md)** - 特征重要性说明
- **[变更日志](CHANGELOG.md)** - 完整版本历史

---

## 🔄 向后兼容

✅ 与 v2.x 核心 API 完全兼容  
✅ `main_pipeline.py` 脚本接口不变  
✅ 所有原有功能保留  
✅ 数据格式和输出保持不变

---

## 📊 版本信息

| 项目 | 说明 |
|------|------|
| **发布日期** | 2026-01-27 |
| **版本类型** | 生产就绪（Production Ready） |
| **Python 版本** | 3.8+ |
| **许可证** | MIT |
| **项目大小** | 27 MB |

---

## 🐛 已知问题

无重大已知问题 ✅

**注意事项：**
- GPU 加速需要 CUDA 支持的 PyTorch 版本
- 大型音频文件（>100MB）可能需要较长处理时间
- 浏览器需要支持 HTML5 和 JavaScript

---

## 📞 支持与反馈

**问题反馈：**
- GitHub Issues: https://github.com/JerryL12345/binaural_vs_stereo/issues

**技术支持：**
- 提供详细的错误日志和复现步骤
- 查阅文档获取使用帮助

---

**SHA256 校验和：**
```
802c0c3ed338f0c209d0489bd1947311bd8144c098f82e0f3716981f0200a29f  binaural_vs_stereo-v3.0.0.zip
```
