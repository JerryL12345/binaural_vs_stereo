# 🚀 Web UI 快速启动指南 (V3.2.0)

## 🆕 V3.2.0 新特性

本版本引入**维度级独立注意力机制**：
- 每个主观维度独立学习63个特征的注意力权重
- 生成11×63维度-特征重要性热力图
- Web界面支持维度级可视化展示和下载

---

## 📌 5 分钟快速开始

### 第一步: 安装依赖
```bash
pip install -r requirements.txt
```

### 第二步: 选择启动方式

#### ⭐ 最推荐: Python启动脚本（智能端口管理）
```bash
python start_flask.py
```
自动检测端口占用并提供处理选项，访问 http://localhost:5001

#### 🥇 Streamlit (最简单)
```bash
streamlit run app_streamlit.py
```
然后自动打开 http://localhost:8501

#### 🥈 完整功能: Flask
```bash
python app_flask.py
```
然后访问 http://localhost:5001

#### 🥉 自动选择: 启动脚本
```bash
# macOS/Linux
./run_web_ui.sh

# Windows
run_web_ui.bat
```

---

## 📦 方案对比

### Streamlit UI ⭐⭐⭐⭐⭐ (推荐新手)

**优点:**
- ✅ 3 行代码启动
- ✅ 自动生成美观 UI
- ✅ 内置交互式图表
- ✅ 无需编写 HTML/CSS
- ✅ 一键部署到 Streamlit Cloud

**缺点:**
- ❌ 功能相对简单
- ❌ 不支持自定义样式

**适用场景:** 快速原型、学生项目、演示展示

### Flask UI ⭐⭐⭐⭐⭐ (功能完整)

**优点:**
- ✅ 完整的 RESTful API
- ✅ 精心设计的前端界面
- ✅ 会话管理和后台处理
- ✅ 完全可定制
- ✅ 生产级别质量

**缺点:**
- ❌ 需要前端代码
- ❌ 部署相对复杂

**适用场景:** 生产环境、企业应用、研究项目

---

## 🎯 使用流程

### 1️⃣ 上传音频文件
- 格式: WAV, MP3, FLAC
- 采样率: 44.1 kHz 或 48 kHz
- 支持批量上传

### 2️⃣ 输入比较数据
```csv
dimension,sample_i,sample_j,result
Brightness,0,1,win
Brightness,0,2,lose
Fullness/Thickness,0,1,tie
```

支持两种方式:
- 上传 CSV 文件
- 手动逐条添加

### 3️⃣ 运行分析
- 选择计算设备: CPU 或 GPU
- 点击"开始分析"
- 实时查看进度

### 4️⃣ 查看结果
- 模型性能指标
- BT 分值图表
- 特征重要性分析
- 下载结果 ZIP

---

## 📊 功能列表

| 功能 | Streamlit | Flask |
|------|:---:|:---:|
| 音频上传 | ✅ | ✅ |
| 批量上传 | ✅ | ✅ |
| CSV 导入 | ✅ | ✅ |
| 手动输入 | ✅ | ✅ |
| 实时进度 | ✅ | ✅ |
| 性能指标 | ✅ | ✅ |
| 图表可视化 | ✅ | ✅ |
| 会话管理 | ❌ | ✅ |
| RESTful API | ❌ | ✅ |
| 后台处理 | ❌ | ✅ |
| 结果导出 | ✅ | ✅ |

---

## 🐳 Docker 快速部署

### Streamlit
```bash
docker-compose --profile streamlit up
# 访问 http://localhost:8501
```

### Flask
```bash
docker-compose --profile flask up
# 访问 http://localhost:5001
```

### 两个都运行
```bash
docker-compose --profile streamlit --profile flask up
```

---

## 🔧 高级配置

### 使用 GPU 加速

**前提条件:**
- NVIDIA GPU
- CUDA 11.8+
- cuDNN

**Streamlit 中:**
在"运行分析"选项卡中选择"cuda"

**Flask 中:**
```bash
curl -X POST http://localhost:5001/api/session/abc123/run-analysis \
  -H "Content-Type: application/json" \
  -d '{"device": "cuda", "sr": 44100}'
```

### 修改端口

**Streamlit:**
```bash
streamlit run app_streamlit.py --server.port 8502
```

**Flask:**
```bash
# 当前默认端口为 5001，如需修改请编辑 app_flask.py 最后一行：
# app.run(debug=False, host='0.0.0.0', port=<你的端口>)
python app_flask.py
```

### 环境变量配置

```bash
# Streamlit
export STREAMLIT_SERVER_PORT=8501

# Flask
export FLASK_ENV=production
export FLASK_DEBUG=False
```

---

## 📈 性能预期

| 场景 | CPU | GPU |
|------|-----|-----|
| **小** (10 样本, 120 比较) | 1-2 分钟 | 30-60 秒 |
| **中** (20 样本, 240 比较) | 3-5 分钟 | 1-2 分钟 |
| **大** (50 样本, 600 比较) | 10-15 分钟 | 3-5 分钟 |

---

## ❌ 常见问题

### "ModuleNotFoundError: No module named 'streamlit'"
```bash
pip install streamlit plotly
```

### "Address already in use"
```bash
# Streamlit 改端口
streamlit run app_streamlit.py --server.port 8502

# Flask 改端口 (编辑 app_flask.py 最后)
```

### "CUDA out of memory"
- 使用 CPU 代替
- 减少样本数量
- 增加批处理大小

### 分析很慢
- 检查 CPU/GPU 使用率
- 减少音频文件数量
- 检查系统资源

---

## 📚 详细文档

- **WEB_UI_GUIDE.md** - 完整使用指南 (详细)
- **WEB_UI_SUMMARY.md** - 实现总结 (技术)

---

## 🎓 数据格式参考

### 音频文件
- 格式: `*.wav`, `*.mp3`, `*.flac`
- 采样率: 44100 Hz 或 48000 Hz
- 声道: 双声道或双耳
- 时长: 2-10 秒

### 比较数据 CSV
```csv
dimension,sample_i,sample_j,result
Brightness,0,1,win
Fullness/Thickness,0,2,lose
Clarity,1,2,tie
```

### 12 个感知维度
1. **Brightness** - 亮度
2. **Fullness/Thickness** - 饱满度/厚度
3. **Clarity** - 清晰度
4. **Spectral Balance** - 频谱平衡
5. **Localization Precision** - 定位精度
6. **Movement Continuity** - 运动连续性
7. **Source Width** - 声源宽度
8. **Source Depth** - 声源深度
9. **Envelopment/Immersion** - 包围感/沉浸感
10. **Externalization** - 外化感
11. **Reverberation Quality** - 混响质量
12. **Spatial Depth** - 空间深度

---

## 🌍 部署到云端

### Streamlit Cloud (最简单)
```bash
# 1. 推送到 GitHub
git push origin main

# 2. 访问 https://share.streamlit.io
# 3. 连接 GitHub 账户
# 4. 选择仓库和分支
# 自动部署！
```

### Heroku (Flask)
```bash
# 1. 创建 Procfile
echo "web: gunicorn app_flask:app" > Procfile

# 2. 部署
heroku create <app-name>
git push heroku main

# 访问 https://<app-name>.herokuapp.com
```

### 自己的服务器
```bash
# 使用 systemd 后台运行
# 或 Docker Compose
docker-compose --profile streamlit up -d
```

---

## 🎯 选择建议

### 新手用户 👶
→ **使用 Streamlit**
- 最简单的启动方式
- 无需学习 HTML/CSS/JS
- 3 分钟快速部署

### 进阶用户 👨‍💻
→ **使用 Flask**
- 更多控制权
- 完整的 API
- 可定制化程度高

### 生产环境 🏢
→ **Flask + Docker**
- 稳定可靠
- 易于扩展
- 专业级质量

### 演示/展示 📺
→ **Streamlit Cloud**
- 一键分享链接
- 无需部署服务器
- 免费托管

---

## 📞 获取帮助

1. **查看日志:** 控制台输出
2. **浏览器工具:** F12 打开开发者工具
3. **文档:** WEB_UI_GUIDE.md
4. **API 文档:** Flask 的 OpenAPI 文档

---

## ✅ 检查清单

- [ ] Python 3.9+ 已安装
- [ ] 依赖已安装: `pip install -r requirements.txt`
- [ ] 音频文件已准备
- [ ] 比较数据已准备
- [ ] 选择了启动方式 (Streamlit 或 Flask)
- [ ] 访问了正确的 URL

---

## 🚀 立即开始！

```bash
# 最快的方式
pip install -r requirements.txt
streamlit run app_streamlit.py

# 或用启动脚本
./run_web_ui.sh  # macOS/Linux
run_web_ui.bat   # Windows
```

在浏览器中打开提示的 URL，开始使用吧! 🎉

---

**版本:** v2.2.0 | **更新日期:** 2026-01-27 | **许可证:** MIT
