#!/usr/bin/env python3
"""
自动将 Python 文件中的英文注释翻译成中文
"""

import re
import os

# 翻译字典
TRANSLATION_MAP = {
    # davidson_bt_model.py
    "Initialize parameters": "初始化参数",
    "Tie parameter": "平局参数",
    "Convert to tensors": "转换为张量",
    "Initialize optimizer": "初始化优化器",
    "Compute log-likelihood": "计算对数似然",
    "Backward pass": "反向传播",
    "Alpha constraint: keep it in [0, 1] for stability": "Alpha 约束: 保持在 [0, 1] 以保证稳定性",
    "Early stopping": "早停机制",
    "Converged at iteration": "在迭代处收敛",
    "Extract and normalize results": "提取并归一化结果",
    "Normalize to 0-100 scale": "归一化至 0-100 范围",
    "Model fitting complete": "模型拟合完成",
    "Compute denominator for all pairs": "计算所有配对的分母",
    "shape:": "形状:",
    "Broadcasting for pairwise comparisons": "用于配对比较的广播",
    "Geometric mean term": "几何平均项",
    "Denominator": "分母",
    "Probabilities": "概率",
    "Clamp to avoid log(0)": "夹紧以避免 log(0)",
    "Log-likelihood": "对数似然",
    
    # audio_features.py
    "Configure logging": "配置日志记录",
    "Initialize extractor": "初始化提取器",
    "Sample rate": "采样率",
    "Window duration": "窗口持续时间",
    "Overlap": "重叠",
    "Window size": "窗口大小",
    "Hop length": "跳跃长度",
    "Load audio": "加载音频",
    "Ensure stereo": "确保立体声",
    "Extract features using sliding window": "使用滑动窗口提取特征",
    "Initialize feature arrays": "初始化特征数组",
    "Process each frame": "处理每一帧",
    "Aggregate statistics": "聚合统计",
    "IACC": "互相关系数",
    "Measures the coherence between left and right channels": "衡量左右声道之间的相关性",
    "Higher values indicate more correlated": "更高的值表示更相关",
    "Max delay to search in milliseconds": "最大延迟搜索范围（毫秒）",
    "Normalize": "归一化",
    "Compute maximum delay samples": "计算最大延迟样本数",
    "Compute cross-correlation for various delays": "计算各延迟的交叉相关",
    "Return maximum absolute correlation": "返回最大绝对相关值",
    "RMS energy difference between left and right channels": "左右声道之间的 RMS 能量差",
    "Energy difference between L/R channels": "L/R 声道之间的能量差",
    "Unit": "单位",
    
    # perceptual_mlp.py
    "Single-hidden-layer neural network for perceptual feature mapping": "用于感知特征映射的单隐藏层神经网络",
    "Architecture:": "架构:",
    "Input layer": "输入层",
    "Hidden layer": "隐藏层",
    "ReLU activation": "ReLU 激活",
    "Dropout": "丢弃",
    "Output layer": "输出层",
    "Leave-One-Out Cross-Validation": "留一法交叉验证",
    "Create train/test split": "创建训练/测试分割",
    "Fit scalers on training data": "在训练数据上拟合缩放器",
    "Convert to tensors": "转换为张量",
    "Create data loader": "创建数据加载器",
    "Create fresh model for this fold": "为此折叠创建新模型",
    "Train": "训练",
    "Evaluate on test set": "在测试集上评估",
    "Get predictions": "获取预测",
    "Compute correlations and RMSE": "计算相关系数和 RMSE",
    "LOOCV Complete": "LOOCV 完成",
    "Mean Correlation": "平均相关系数",
    "Mean RMSE": "平均 RMSE",
    "Per-dimension performance": "每个维度的性能",
    "Correlation": "相关系数",
    
    # main_pipeline.py
    "Complete system for spatial audio perceptual modeling": "空间音频感知建模的完整系统",
    "Initialize the system": "初始化系统",
    "Storage for results": "结果存储",
    "Fit Davidson-BT models for each subjective dimension": "为每个主观维度拟合 Davidson-BT 模型",
    "Fitted BT scores and alpha parameters": "拟合的 BT 分值和 alpha 参数",
    "Extract objective features from audio files": "从音频文件提取客观特征",
    "Train MLP models with LOOCV": "使用 LOOCV 训练 MLP 模型",
    "Generate dummy paired comparison data for demonstration": "生成用于演示的虚拟配对比较数据",
    "Fit BT models": "拟合 BT 模型",
    "Generate dummy BT scores for all 24 samples, 12 dimensions": "为所有 24 个样本、12 个维度生成虚拟 BT 分值",
    "Generate dummy features for all 24 samples": "为所有 24 个样本生成虚拟特征",
    "Train MLP models": "训练 MLP 模型",
    "Save results": "保存结果",
    "System pipeline complete": "系统管道完成",
    
    # data_utils.py
    "Manage paired comparison data loading and validation": "管理配对比较数据加载和验证",
    "Load comparison matrices from CSV files": "从 CSV 文件加载比较矩阵",
    "Expected format": "预期格式",
    "Create DataFrame combining audio metadata with BT scores": "创建将音频元数据与 BT 分值结合的 DataFrame",
    "Save comprehensive summary of all results": "保存所有结果的全面总结",
}

def translate_comments(content):
    """翻译文件内容中的注释"""
    for english, chinese in TRANSLATION_MAP.items():
        # 处理 # 注释
        content = re.sub(
            r'#\s+' + re.escape(english),
            f'# {chinese}',
            content
        )
        # 处理多行字符串中的内容
        content = content.replace(english, chinese)
    
    return content

def process_file(filepath):
    """处理单个文件"""
    print(f"处理: {filepath}")
    
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    translated = translate_comments(content)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(translated)
    
    print(f"✓ 完成: {filepath}")

if __name__ == '__main__':
    python_files = [
        'davidson_bt_model.py',
        'audio_features.py',
        'perceptual_mlp.py',
        'main_pipeline.py',
        'data_utils.py',
        'config.py',
        'demo.py',
        'usage_examples.py',
        'test_system.py',
    ]
    
    for f in python_files:
        if os.path.exists(f):
            process_file(f)
