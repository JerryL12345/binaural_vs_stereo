"""
演示 Attention MLP 架构的使用和特征重要性分析

展示内容:
1. Attention MLP 的架构优势
2. 特征重要性分析
3. 与旧架构的性能对比
"""

import numpy as np
import torch
import logging
from pathlib import Path

from audio_features import AudioFeatureExtractor
from perceptual_mlp import PerceptualMLPTrainer, PerceptualMLP

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def demo_attention_mlp():
    """演示 Attention MLP 的完整功能"""
    
    print("="*80)
    print("🎵 Attention MLP 架构演示")
    print("="*80)
    
    # ========== 1. 模拟数据（60+ 维特征 × 24 样本） ==========
    print("\n📊 生成模拟数据...")
    n_samples = 24
    n_features = 63  # AudioFeatureExtractor 的输出维度
    n_dimensions = 12  # 12 个感知维度
    
    np.random.seed(42)
    X = np.random.randn(n_samples, n_features)
    Y = np.random.randn(n_samples, n_dimensions) * 20 + 50  # BT 分值 [0-100]
    
    print(f"✓ 特征矩阵: {X.shape} (样本 × 特征)")
    print(f"✓ 目标分值: {Y.shape} (样本 × 感知维度)")
    
    # ========== 2. 初始化 Attention MLP ==========
    print("\n🤖 初始化 Attention MLP 训练器...")
    trainer = PerceptualMLPTrainer(
        input_dim=n_features,
        hidden_dim=64,  # 新架构: 主干维度 64 (编码器: 128→64→32)
        learning_rate=0.001,
        batch_size=4,
        max_epochs=500,
        device='cpu',
        verbose=True
    )
    
    print(f"✓ 架构: Attention + 编码器 (128→64→32) + 输出层")
    print(f"✓ 参数: 隐藏层=64, 学习率=0.001, 最大周期=500")
    
    # ========== 3. 训练模型（LOOCV） ==========
    print("\n🔄 开始留一法交叉验证训练...")
    print("   (这将训练 24 个模型，每次留一个样本作为测试集)")
    
    results = trainer.train_loocv(X, Y)
    
    # ========== 4. 查看结果 ==========
    print("\n📈 训练结果:")
    print(f"   平均相关系数: {results['mean_correlation']:.4f}")
    print(f"   平均 RMSE: {results['mean_rmse']:.4f}")
    
    print("\n📋 各维度性能:")
    for i, dim_name in enumerate(results['dimension_names']):
        print(f"   {i+1:2d}. {dim_name:30s} | r={results['correlations'][i]:.4f} | RMSE={results['rmse'][i]:.4f}")
    
    # ========== 5. 分析特征重要性 ==========
    print("\n🔍 特征重要性分析 (注意力权重):")
    feature_importance = results['feature_importance']
    
    # 生成模拟特征名称
    feature_names = [f"feature_{i+1}" for i in range(n_features)]
    
    # 排序并显示 Top 10
    top_indices = np.argsort(feature_importance)[::-1][:10]
    print("\n   Top 10 最重要特征:")
    for rank, idx in enumerate(top_indices, 1):
        print(f"      {rank:2d}. {feature_names[idx]:20s} | 重要性={feature_importance[idx]:.4f}")
    
    # ========== 6. 可视化特征重要性 ==========
    print("\n📊 生成特征重要性可视化...")
    output_dir = Path('./results')
    output_dir.mkdir(exist_ok=True)
    
    PerceptualMLPTrainer.plot_feature_importance(
        feature_importance=feature_importance,
        feature_names=feature_names,
        top_k=20,
        save_path=str(output_dir / 'demo_feature_importance.pdf')
    )
    print(f"✓ 特征重要性图已保存: {output_dir / 'demo_feature_importance.pdf'}")
    
    # ========== 7. 架构对比说明 ==========
    print("\n" + "="*80)
    print("📐 架构对比")
    print("="*80)
    
    comparison = """
    旧架构 (v2.0):
      输入 (60+) → 隐藏层 (16) → 输出 (12)
      问题: 信息瓶颈（60→16 压缩过大）
      
    新架构 (Attention MLP):
      输入 (60+) → 注意力权重 → BatchNorm
                 ↓
      编码器层1 (128) + BatchNorm + ReLU + Dropout(0.3)
                 ↓
      编码器层2 (64)  + BatchNorm + ReLU + Dropout(0.2)
                 ↓
      编码器层3 (32)  + BatchNorm + ReLU + Dropout(0.1)
                 ↓
      输出层 (12)
      
    优势:
      ✓ 逐步降维 (128→64→32)，避免信息瓶颈
      ✓ 特征注意力自动学习重要特征
      ✓ BatchNorm 稳定训练
      ✓ 渐进式 Dropout 防过拟合
      ✓ 可解释性强（可提取注意力权重）
    """
    print(comparison)
    
    # ========== 8. 实际使用示例 ==========
    print("\n" + "="*80)
    print("💡 实际项目使用示例")
    print("="*80)
    
    usage_example = """
    # 1. 提取音频特征
    extractor = AudioFeatureExtractor(sr=44100)
    X = extractor.extract_batch(audio_files)
    
    # 2. 从 BT 模型获取感知分值
    Y = bt_scores_matrix  # (n_samples, 12)
    
    # 3. 训练 Attention MLP
    trainer = PerceptualMLPTrainer(
        input_dim=X.shape[1],
        hidden_dim=64,
        device='cuda'  # 使用 GPU 加速
    )
    results = trainer.train_loocv(X, Y)
    
    # 4. 分析特征重要性
    PerceptualMLPTrainer.plot_feature_importance(
        feature_importance=results['feature_importance'],
        feature_names=extractor.feature_names,
        save_path='./results/feature_importance.pdf'
    )
    
    # 5. 在论文中讨论
    #    - 哪些特征对哪个感知维度最重要？
    #    - 注意力机制如何自动选择关键特征？
    #    - 与理论预期是否一致？
    """
    print(usage_example)
    
    print("\n✅ 演示完成！")
    print(f"📁 结果保存在: {output_dir.absolute()}")
    print("\n💡 提示: 运行 `python main_pipeline.py` 使用真实数据训练模型")


if __name__ == '__main__':
    demo_attention_mlp()
