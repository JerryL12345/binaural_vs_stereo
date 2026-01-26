"""快速测试 Attention MLP 的核心功能"""
import numpy as np
import torch
from perceptual_mlp import PerceptualMLP

print("="*60)
print("测试 Attention MLP 架构")
print("="*60)

# 创建模型
model = PerceptualMLP(input_dim=63, hidden_dim=64, output_dim=12)
print(f"\n✓ 模型创建成功")
print(f"  输入维度: 63")
print(f"  隐藏维度: 64")
print(f"  输出维度: 12")

# 测试前向传播
print("\n测试前向传播...")
x = torch.randn(4, 63)  # 批次大小 4
output, attention = model(x, return_attention=True)

print(f"✓ 输入形状: {x.shape}")
print(f"✓ 输出形状: {output.shape}")
print(f"✓ 注意力权重形状: {attention.shape}")

# 测试单样本
print("\n测试单样本（LOOCV 场景）...")
model.eval()
x_single = torch.randn(1, 63)
output_single, attention_single = model(x_single, return_attention=True)
print(f"✓ 单样本输入: {x_single.shape}")
print(f"✓ 单样本输出: {output_single.shape}")

# 打印架构信息
print("\n" + "="*60)
print("模型架构详情")
print("="*60)
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"总参数: {total_params:,}")
print(f"可训练参数: {trainable_params:,}")

print("\n层级结构:")
for name, module in model.named_children():
    print(f"  - {name}: {module.__class__.__name__}")

print("\n✅ 所有测试通过！")
