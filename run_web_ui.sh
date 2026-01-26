#!/bin/bash

# 空间音频感知建模系统 - Web UI 启动脚本

echo "================================"
echo "空间音频感知建模系统 v2.2.0"
echo "Web UI 启动脚本"
echo "================================"
echo ""

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python 版本: $python_version"

# Install dependencies
echo ""
echo "正在检查依赖..."
pip install -q -r requirements.txt 2>/dev/null || {
    echo "❌ 依赖安装失败"
    echo "请手动运行: pip install -r requirements.txt"
    exit 1
}
echo "✓ 依赖已安装"

# Choose UI
echo ""
echo "选择启动方式:"
echo "1) Streamlit UI (推荐 - 简单易用)"
echo "2) Flask UI (功能完整)"
echo "3) 退出"
echo ""

read -p "请输入选择 (1-3): " choice

case $choice in
    1)
        echo ""
        echo "启动 Streamlit Web UI..."
        echo "访问: http://localhost:8501"
        echo "按 Ctrl+C 停止服务"
        echo ""
        streamlit run app_streamlit.py
        ;;
    2)
        echo ""
        echo "启动 Flask Web UI..."
        echo "访问: http://localhost:5000"
        echo "按 Ctrl+C 停止服务"
        echo ""
        python app_flask.py
        ;;
    3)
        echo "已退出"
        exit 0
        ;;
    *)
        echo "❌ 无效选择"
        exit 1
        ;;
esac
