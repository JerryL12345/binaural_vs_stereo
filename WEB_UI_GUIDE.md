# Web UI 使用指南 (V3.2.0)

> **快速启动 v3.2.0**：维度级注意力机制 + Web可视化
> ```bash
> python app_flask.py  # 启动Flask服务器 (端口5001)
> # 访问 http://localhost:5001
> ```

本项目提供Web UI界面来与空间音频感知建模系统交互。

## V3.2.0 新特性

### 维度级注意力可视化
- **11×63维度-特征热力图**：展示每个维度对不同特征的注意力权重
- **维度级CSV导出**：下载完整的11×63权重矩阵
- **独立维度图表**：11个维度各自的TOP-20特征排序图
- **实时预览**：Web界面直接显示热力图

## 选择方案

### 方案 1: Streamlit UI (推荐 - 简单易用)

**优点:**
- 无需编写 HTML/CSS/JS，快速部署
- 所有代码在单个 Python 文件中
- 自动支持实时更新
- 响应式设计，移动端友好

**缺点:**
- 功能相对简单
- 不支持自定义前端设计

**快速开始:**
```bash
# 安装依赖
pip install streamlit plotly pandas numpy

# 运行 Streamlit 应用
streamlit run app_streamlit.py

# 打开浏览器访问
# http://localhost:8501
```

---

### 方案 2: Flask + HTML/JS UI (功能完整)

**优点:**
- 完全自定义的前端界面
- RESTful API 设计
- 会话管理和后台任务支持
- 更好的用户体验

**缺点:**
- 需要部署额外的 HTML、CSS、JS 文件
- 设置相对复杂

**快速开始:**
```bash
# 安装依赖（已包含在requirements.txt中）
pip install -r requirements.txt

# 运行 Flask 应用 - 推荐方式（自动处理端口占用）
python start_flask.py

# 或直接运行
python app_flask.py

# 打开浏览器访问
# http://localhost:5001
```

---

## 详细功能对比

| 功能 | Streamlit UI | Flask UI |
|------|-------------|----------|
| 音频上传 | ✅ | ✅ |
| 批量上传 | ✅ | ✅ |
| CSV 导入 | ✅ | ✅ |
| 手动输入比较 | ✅ | ✅ |
| 实时进度显示 | ✅ | ✅ |
| 结果可视化 | ✅ | ✅ |
| 会话管理 | ❌ | ✅ |
| 后台处理 | ❌ | ✅ |
| 自定义样式 | ❌ | ✅ |
| 移动端支持 | ✅ | ✅ |

---

## Streamlit UI 详细使用

### 界面结构

```
📊 首页
  ├── 系统概览
  ├── 系统工作流程
  ├── 主要功能
  └── 快速开始

🎙️ 音频管理
  ├── 上传音频文件
  └── 查看已加载文件

📝 比较数据
  ├── 上传 CSV
  ├── 手动输入
  └── 当前比较数据

▶️ 运行分析
  ├── 管道参数设置
  ├── 开始分析按钮
  └── 进度显示

📈 结果查看
  ├── 模型性能
  ├── BT 分值
  ├── 特征提取
  └── 特征重要性

❓ 帮助文档
  ├── 快速开始指南
  ├── 数据格式要求
  ├── 技术细节
  └── 常见问题
```

### 典型工作流

1. **首页**：了解系统概览
2. **🎙️ 音频管理**：
   - 点击"上传音频文件"
   - 选择 WAV/MP3/FLAC 文件
   - 支持多选
3. **📝 比较数据**：
   - 选择"上传 CSV"或"手动输入"
   - 上传 CSV 或逐条添加比较记录
4. **▶️ 运行分析**：
   - 选择计算设备（CPU/GPU）
   - 点击"开始分析"
   - 实时查看进度
5. **📈 结果查看**：
   - 查看模型性能指标
   - 分析特征重要性

---

## Flask UI 详细使用

### 安装依赖

```bash
pip install flask flask-cors pandas numpy soundfile
```

### 项目结构

```
.
├── app_flask.py          # Flask 应用主文件
├── templates/
│   └── index.html        # HTML 前端
└── static/
    └── app.js            # JavaScript 逻辑
```

### 运行应用

```bash
# 推荐：使用智能启动脚本（自动处理端口占用）
python start_flask.py

# 或直接启动
python app_flask.py

# 或使用生产服务器
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5001 app_flask.py
```

### API 端点

#### 会话管理
- `POST /api/session/create` - 创建新会话
- `GET /api/session/<session_id>` - 获取会话信息

#### 音频管理
- `POST /api/session/<session_id>/upload-audio` - 上传音频文件
- `GET /api/session/<session_id>/audio-files` - 列出音频文件

#### 比较数据
- `POST /api/session/<session_id>/comparison-data` - 上传 CSV
- `GET /api/session/<session_id>/comparison-data` - 获取比较数据
- `POST /api/session/<session_id>/add-comparison` - 添加单条记录

#### 分析
- `POST /api/session/<session_id>/run-analysis` - 启动分析
- `GET /api/session/<session_id>/results` - 获取结果
- `GET /api/session/<session_id>/download-results` - 下载结果 ZIP

#### 健康检查
- `GET /api/health` - 服务状态

### 请求示例

#### 创建会话
```bash
curl -X POST http://localhost:5001/api/session/create
```

#### 上传音频
```bash
curl -X POST http://localhost:5001/api/session/abc123/upload-audio \
  -F "file=@sample.wav"
```

#### 上传比较数据
```bash
curl -X POST http://localhost:5001/api/session/abc123/comparison-data \
  -F "file=@comparison_data.csv"
```

#### 运行分析
```bash
curl -X POST http://localhost:5001/api/session/abc123/run-analysis \
  -H "Content-Type: application/json" \
  -d '{"device": "cpu", "sr": 44100}'
```

---

## 数据格式

### 音频文件
- **格式**: WAV, MP3, FLAC
- **采样率**: 44.1 kHz 或 48 kHz
- **声道**: 双声道或双耳
- **时长**: 2-10 秒
- **文件大小**: 单个文件不超过 50 MB

### 比较数据 CSV

**格式:**
```csv
dimension,sample_i,sample_j,result
Brightness,0,1,win
Brightness,0,2,lose
Brightness,1,2,tie
Fullness/Thickness,0,1,win
```

**列说明:**
- `dimension`: 12 个感知维度之一
- `sample_i`, `sample_j`: 样本索引 (0-based)
- `result`: 比较结果 (`win`, `lose`, `tie`)

**支持的维度 (12 个):**
1. Brightness (亮度)
2. Fullness/Thickness (饱满度)
3. Clarity (清晰度)
4. Spectral Balance (频谱平衡)
5. Localization Precision (定位精度)
6. Movement Continuity (运动连续性)
7. Source Width (声源宽度)
8. Source Depth (声源深度)
9. Envelopment/Immersion (包围感)
10. Externalization (外化感)
11. Reverberation Quality (混响质量)
12. Spatial Depth (空间深度)

---

## 性能优化

### 使用 GPU 加速

#### Streamlit
```python
# 在"运行分析"标签页中选择"cuda"设备
```

#### Flask
```bash
curl -X POST http://localhost:5001/api/session/abc123/run-analysis \
  -H "Content-Type: application/json" \
  -d '{"device": "cuda", "sr": 44100}'
```

**前提条件:**
- NVIDIA GPU
- CUDA 11.8+
- cuDNN
- PyTorch with CUDA support

### 推荐参数

| 参数 | 推荐值 | 范围 |
|------|--------|------|
| 样本数 | 20 | 10-50 |
| 采样率 | 44100 | 44100, 48000 |
| 每维度比较数 | 25 | 15-50 |
| 批处理大小 | 8 | 1-32 |

### 耗时预估

| 场景 | CPU | GPU |
|------|-----|-----|
| 小 (10 样本, 120 比较) | 1-2 分钟 | 30-60 秒 |
| 中 (20 样本, 240 比较) | 3-5 分钟 | 1-2 分钟 |
| 大 (50 样本, 600 比较) | 10-15 分钟 | 3-5 分钟 |

---

## 故障排除

### Streamlit 常见问题

**问题: "ModuleNotFoundError: No module named 'streamlit'"**
```bash
pip install streamlit plotly
```

**问题: "Address already in use"**
```bash
streamlit run app_streamlit.py --server.port 8502
```

**问题: "CUDA out of memory"**
- 使用 CPU 代替
- 减少样本数
- 增加分页大小

### Flask 常见问题

**问题: "Connection refused"**
- 检查 Flask 是否正在运行
- 检查防火墙设置
- 尝试访问 http://localhost:5001

**问题: "File upload limit exceeded"**
- 修改 `app_flask.py` 中的 `MAX_FILE_SIZE`

**问题: "Analysis timeout"**
- 增加轮询间隔
- 使用 GPU 加速
- 检查系统资源

---

## 部署到生产环境

### Streamlit 部署 (Streamlit Cloud)

```bash
# 将代码推送到 GitHub
git push origin main

# 访问 https://streamlit.io/cloud
# 连接 GitHub 账户
# 选择仓库和分支
# 部署应用
```

### Flask 部署 (Heroku)

```bash
# 创建 Procfile
echo "web: gunicorn app_flask:app" > Procfile

# 创建 requirements.txt
pip freeze > requirements.txt

# 部署到 Heroku
heroku create <app-name>
git push heroku main
```

### Docker 部署

```dockerfile
FROM python:3.10

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# 对于 Streamlit
CMD ["streamlit", "run", "app_streamlit.py", "--server.port=8501"]

# 对于 Flask
# CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:5001", "app_flask:app"]
```

```bash
docker build -t audio-perception .
docker run -p 8501:8501 audio-perception  # Streamlit
# 或
docker run -p 5001:5001 audio-perception  # Flask
```

---

## 开发指南

### 添加新的可视化

#### Streamlit
```python
# 在 show_results() 中添加
import plotly.express as px

fig = px.line(data, x='x', y='y', title='My Chart')
st.plotly_chart(fig, use_container_width=True)
```

#### Flask
```javascript
// 在 static/app.js 中添加
const ctx = document.getElementById('myChart').getContext('2d');
new Chart(ctx, {
    type: 'line',
    data: chartData,
    options: chartOptions
});
```

### 自定义 CSS

#### Streamlit
```python
st.markdown("""
<style>
    .custom-class {
        background-color: #f0f2f6;
        padding: 20px;
    }
</style>
""", unsafe_allow_html=True)
```

#### Flask
编辑 `templates/index.html` 中的 `<style>` 标签

---

## 更多资源

- [Streamlit 文档](https://docs.streamlit.io)
- [Flask 文档](https://flask.palletsprojects.com)
- [Plotly 文档](https://plotly.com/python)
- [Bootstrap 5 文档](https://getbootstrap.com/docs/5.0)

---

## 许可证

MIT License - 详见 LICENSE 文件
