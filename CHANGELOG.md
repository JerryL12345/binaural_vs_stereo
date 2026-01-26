# 变更日志 (Changelog)

## [3.0.0] - 2026-01-27

### 🎉 新增 (Added)

- **Web UI 界面** - 完整的 Flask Web 应用，提供用户友好的交互界面
  - 音频文件上传和管理
  - 对比数据上传和手动添加
  - 实时分析进度显示
  - 结果下载（ZIP、RAR、tar.gz）

- **API 端点** - RESTful API 接口（5+ 新端点）
  - `/api/session/create` - 创建新会话
  - `/api/session/{id}/upload-audio` - 上传音频
  - `/api/session/{id}/comparison-data` - 处理对比数据
  - `/api/session/{id}/run-analysis` - 启动分析
  - `/api/session/{id}/attention-viz` - 获取注意力可视化

- **特征重要性可视化** - 自动生成注意力权重可视化
  - 特征重要性排序
  - PDF 和 PNG 格式输出
  - Web UI 中的预览和下载

- **后端优化**
  - matplotlib Agg 后端支持后台处理
  - 异常处理和错误报告改进
  - CORS 跨域支持

### 🔧 改进 (Improved)

- **特征相关性热力图** - 增强可读性
  - 自适应图表大小
  - 改进的标签显示
  - 所有坐标轴标签完整显示

- **测试和验证**
  - 增强的错误处理
  - 更好的日志记录

- **文档**
  - 快速开始指南 (QUICK_START_WEB_UI.md)
  - 使用指南更新 (USAGE_GUIDE.md)
  - 注意力可视化文档 (ATTENTION_VIZ_GUIDE.md)

### 🗑️ 删除 (Removed)

- 过时的 v2.1.0 版本文档
- 重复的指南文档 (WEB_UI_COMPLETE.md, WEB_UI_SUMMARY.md 等)
- 临时测试文件和演示代码
- 缓存目录 (uploads, test_audio, test_data 等)
- 不必要的启动脚本 (run_web_ui.bat)

### 📦 项目结构 (Project Size)

- 从 223M 优化到 27M（项目体积减少 88%）
- 移除所有缓存文件和临时数据
- 保持所有核心功能和文档

### 🔄 技术栈更新

- Flask Web UI 完全集成
- 前端修复（JavaScript 函数调用处理）
- 后端 API 标准化

## [2.2.0] - 2026-01-20

### 特性
- 注意力 MLP 感知回归模型
- 特征重要性分析
- Davidson-BT 统计模型
- 完整的音频特征提取

---

## 发布说明

### v3.0.0 目标

✅ **生产就绪** - Web UI 完全可用
✅ **代码清洁** - 移除所有过时代码
✅ **文档完整** - 核心文档已更新
✅ **性能优化** - 项目体积大幅优化

### 向后兼容性

v3.0.0 维持与 v2.x 的核心 API 兼容性。如需使用旧的脚本接口，请参考 `main_pipeline.py`。

### 已知问题

无已知关键问题。

### 下一版本计划

- [ ] Docker 容器优化
- [ ] 对标准数据集的基准测试
- [ ] 批量处理优化
