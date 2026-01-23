#!/bin/bash
# 构建发布包脚本
# Build release package script

set -e  # 遇到错误立即退出

echo "🚀 开始构建 Spatial Audio Perceptual Modeling System 发布包..."
echo ""

# 清理之前的构建
echo "🧹 清理之前的构建产物..."
rm -rf build/ dist/ *.egg-info/
find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
find . -type f -name "*.pyc" -delete 2>/dev/null || true

# 更新构建工具
echo "📦 更新构建工具..."
pip install --upgrade pip setuptools wheel build twine

# 构建分发包
echo "🔨 构建 wheel 和 source distribution..."
python -m build

# 检查构建产物
echo ""
echo "✅ 构建完成！生成的文件："
ls -lh dist/

# 验证包
echo ""
echo "🔍 验证包完整性..."
twine check dist/*

echo ""
echo "✨ 发布包构建成功！"
echo ""
echo "📋 生成的文件："
echo "   • Source Distribution: dist/*.tar.gz"
echo "   • Wheel Package: dist/*.whl"
echo ""
echo "📤 下一步："
echo "   1. 在 GitHub 上创建新 Release (v1.0.0)"
echo "   2. 上传 dist/ 目录中的两个文件到 Release Assets"
echo ""
echo "💡 安装命令（用户端）："
echo "   pip install spatial-audio-perceptual-modeling-1.0.0-py3-none-any.whl"
echo "   或者从 GitHub Release 直接安装："
echo "   pip install https://github.com/JerryL12345/binaural_vs_stereo/releases/download/v1.0.0/spatial_audio_perceptual_modeling-1.0.0-py3-none-any.whl"
