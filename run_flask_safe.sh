#!/bin/bash

# 空间音频感知建模系统 - Flask 安全启动脚本
# 功能: 自动检查端口占用，并自动清理或使用备用端口

set -e

PORT=${1:-5001}
DEFAULT_PORT=5001

echo "================================"
echo "Flask Web UI 安全启动脚本"
echo "================================"
echo ""

# Function to check if port is in use
check_port() {
    if lsof -Pi :$1 -sTCP:LISTEN -t >/dev/null 2>&1; then
        return 0  # Port is in use
    else
        return 1  # Port is free
    fi
}

# Function to kill process using port
kill_port_process() {
    local port=$1
    local pid=$(lsof -ti:$port)
    if [ -n "$pid" ]; then
        echo "🔴 发现端口 $port 被占用 (PID: $pid)"
        read -p "是否终止该进程？(y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            kill -9 $pid 2>/dev/null || true
            echo "✓ 进程已终止"
            sleep 1
            return 0
        else
            return 1
        fi
    fi
    return 0
}

# Function to find available port
find_available_port() {
    local port=$1
    local max_port=$((port + 10))
    
    while [ $port -le $max_port ]; do
        if ! check_port $port; then
            echo $port
            return 0
        fi
        port=$((port + 1))
    done
    
    return 1
}

# Check if port is available
if check_port $PORT; then
    echo "⚠️  端口 $PORT 已被占用"
    echo ""
    echo "选择处理方式:"
    echo "1) 自动终止占用进程"
    echo "2) 使用备用端口"
    echo "3) 退出"
    read -p "请选择 (1-3) [默认: 1]: " choice
    choice=${choice:-1}
    
    case $choice in
        1)
            if ! kill_port_process $PORT; then
                echo "❌ 用户选择不终止进程，退出"
                exit 1
            fi
            ;;
        2)
            NEW_PORT=$(find_available_port $PORT)
            if [ -z "$NEW_PORT" ]; then
                echo "❌ 无可用端口"
                exit 1
            fi
            PORT=$NEW_PORT
            echo "✓ 将使用端口 $PORT"
            ;;
        *)
            echo "退出"
            exit 0
            ;;
    esac
fi

# Verify port is now free
if check_port $PORT; then
    echo "❌ 端口 $PORT 仍被占用，启动失败"
    exit 1
fi

echo "✓ 端口 $PORT 可用"
echo ""
echo "启动 Flask 应用..."
echo "访问: http://localhost:$PORT"
echo "按 Ctrl+C 停止服务"
echo ""
echo "================================"
echo ""

# Set environment variable for custom port (if different from default)
export FLASK_PORT=$PORT

# Run Flask app with custom port
cd "$(dirname "$0")"

# Create a temporary Python script to run Flask with custom port
python3 << EOF
import sys
import os

# Set the port before importing the Flask app
os.environ['FLASK_PORT'] = str($PORT)

# Modify sys.argv to pass the port if the app uses it
import app_flask
app_flask.app.run(debug=False, host='0.0.0.0', port=$PORT)
EOF
