"""
演示脚本: 完整工作流程
展示如何端到端使用空间音频感知建模系统。
"""

import numpy as np
import pandas as pd
import logging
from pathlib import Path
import sys

from davidson_bt_model import DavidsonBTExtended
from audio_features import AudioFeatureExtractor
from perceptual_mlp import PerceptualMLPTrainer, PerceptualMLP
from data_utils import ComparisonDataManager, AudioFileOrganizer, BehaviorDataManager

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('spatial_audio_system.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def demo_davidson_bt_model():
    """
    演示 1: 将 Davidson-BT 模型拟合到配对比较数据。
    """
    logger.info("\n" + "="*70)
    logger.info("演示 1: DAVIDSON-BT 模型")
    logger.info("="*70)
    
    # 生成虚拟比较数据
    n_items = 24  # 3 个类别 * 4 个样本 * 2 种渲染模式
    
    # 创建合成比较结果
    # 实际上，这些来自人工听音测试
    np.random.seed(42)
    win_matrix = np.random.poisson(lam=2.0, size=(n_items, n_items))
    lose_matrix = np.random.poisson(lam=2.0, size=(n_items, n_items))
    tie_matrix = np.random.poisson(lam=1.0, size=(n_items, n_items))
    
    # 清除对角线（无自比较）
    np.fill_diagonal(win_matrix, 0)
    np.fill_diagonal(lose_matrix, 0)
    np.fill_diagonal(tie_matrix, 0)
    
    logger.info(f"\n比较矩阵统计:")
    logger.info(f"  总胜利数: {np.sum(win_matrix)}")
    logger.info(f"  总失败数: {np.sum(lose_matrix)}")
    logger.info(f"  总平局数: {np.sum(tie_matrix)}")
    
    # 拟合模型
    model = DavidsonBTExtended(
        n_items=n_items,
        learning_rate=0.01,
        max_iterations=1000,
        device='cpu',
        verbose=True
    )
    
    beta_scores, alpha = model.fit(win_matrix, lose_matrix, tie_matrix)
    
    logger.info(f"\n模型结果:")
    logger.info(f"  α (平局参数): {alpha:.4f}")
    logger.info(f"  β (感知分值) - 最小值: {beta_scores.min():.2f}, 最大值: {beta_scores.max():.2f}")
    logger.info(f"  β - 平均值: {beta_scores.mean():.2f}, 标准差: {beta_scores.std():.2f}")
    
    # 显示最佳和最差的项目
    top_5_idx = np.argsort(beta_scores)[-5:][::-1]
    bottom_5_idx = np.argsort(beta_scores)[:5]
    
    logger.info(f"\n  前 5 项（最佳质量）:")
    for rank, idx in enumerate(top_5_idx, 1):
        logger.info(f"    {rank}. 项目 {idx}: {beta_scores[idx]:.2f}")
    
    logger.info(f"\n  后 5 项（最差质量）:")
    for rank, idx in enumerate(bottom_5_idx, 1):
        logger.info(f"    {rank}. 项目 {idx}: {beta_scores[idx]:.2f}")
    
    # 测试概率预测
    logger.info(f"\n示例概率预测:")
    for i, j in [(0, 1), (5, 10), (15, 20)]:
        p_i, p_tie, p_j = model.predict_probabilities(i, j)
        logger.info(f"  P(项目_{i} > 项目_{j}) = {p_i:.3f}, "
                   f"P(平局) = {p_tie:.3f}, P(项目_{i} < 项目_{j}) = {p_j:.3f}")
    
    return beta_scores, alpha, model


def demo_feature_extraction():
    """
    演示 2: 提取音频特征。
    """
    logger.info("\n" + "="*70)
    logger.info("演示 2: 音频特征提取")
    logger.info("="*70)
    
    # 初始化提取器
    extractor = AudioFeatureExtractor(
        sr=44100,
        window_duration=1.0,
        overlap=0.0,
        device='cpu'
    )
    
    logger.info(f"\n特征提取器配置:")
    logger.info(f"  采样率: {extractor.sr} Hz")
    logger.info(f"  窗口持续时间: {extractor.window_duration} s")
    logger.info(f"  重叠: {extractor.overlap * 100}%")
    logger.info(f"  窗口大小: {extractor.window_size} 个样本")
    logger.info(f"  跳跃长度: {extractor.hop_length} 个样本")
    
    logger.info(f"\n可提取的特征:")
    logger.info(f"  1. IACC (互相关系数)")
    logger.info(f"     - 衡量 L/R 通道之间的空间相干性")
    logger.info(f"     - 范围: [0, 1] (越高 = 相关性越强)")
    logger.info(f"  2. ILD (电平差)")
    logger.info(f"     - L/R 通道之间的能量差异")
    logger.info(f"     - 单位: dB")
    logger.info(f"  3. 频谱质心 (亮度)")
    logger.info(f"     - 频域中的质量中心")
    logger.info(f"     - 单位: Hz")
    logger.info(f"  4. 频谱平坦性 (音色特性)")
    logger.info(f"     - 几何平均数与算术平均数的比率")
    logger.info(f"     - 范围: [0, 1] (1 = 白噪声)")
    logger.info(f"  5. RMS 能量")
    logger.info(f"     - 响度测量")
    logger.info(f"     - 单位: 线性幅度")
    
    # 为演示生成合成特征数据
    n_samples = 24
    n_features = 10  # (iacc_mean, iacc_std, ild_mean, ild_std,
                      #  spec_centroid_mean, spec_centroid_std,
                      #  spec_flatness_mean, spec_flatness_std,
                      #  rms_energy_mean, rms_energy_std)
    
    np.random.seed(42)
    feature_matrix = np.random.randn(n_samples, n_features) * 10 + 50
    
    feature_names = [
        'iacc_mean', 'iacc_std',
        'ild_mean', 'ild_std',
        'spec_centroid_mean', 'spec_centroid_std',
        'spec_flatness_mean', 'spec_flatness_std',
        'rms_energy_mean', 'rms_energy_std'
    ]
    
    logger.info(f"\n生成的合成特征矩阵:")
    logger.info(f"  形状: {feature_matrix.shape}")
    logger.info(f"  特征名称: {feature_names}")
    
    # 统计
    logger.info(f"\n特征统计:")
    for feat_idx, feat_name in enumerate(feature_names):
        logger.info(f"  {feat_name}: 平均值={feature_matrix[:, feat_idx].mean():.2f}, "
                   f"标准差={feature_matrix[:, feat_idx].std():.2f}")
    
    return feature_matrix, feature_names


def demo_perceptual_mlp():
    """
    演示 3: 使用 LOOCV 训练 MLP。
    """
    logger.info("\n" + "="*70)
    logger.info("演示 3: 感知 MLP WITH LOOCV")
    logger.info("="*70)
    
    # 从演示 2 获取特征
    X, feature_names = demo_feature_extraction()
    
    # 生成主观 BT 分值
    n_samples = 24
    n_dims = 12  # 12 个感知维度
    
    np.random.seed(42)
    Y = np.random.uniform(0, 100, (n_samples, n_dims))
    
    # 添加一些相关性以使其更加逼真
    for i in range(n_dims):
        Y[:, i] += X[:, 0] * 5  # 与第一个特征相关
    
    logger.info(f"\n输入数据:")
    logger.info(f"  X 形状: {X.shape} (客观特征)")
    logger.info(f"  Y 形状: {Y.shape} (主观 BT 分值)")
    
    # 初始化训练器
    trainer = PerceptualMLPTrainer(
        input_dim=X.shape[1],
        hidden_dim=16,
        learning_rate=0.001,
        batch_size=4,
        max_epochs=100,  # 为了演示而减少
        device='cpu',
        verbose=True
    )
    
    logger.info(f"\nMLP 架构:")
    logger.info(f"  输入层: {X.shape[1]} 个特征")
    logger.info(f"  隐藏层: 16 个单元，ReLU 激活")
    logger.info(f"  Dropout: 10%")
    logger.info(f"  输出层: 12 个感知维度")
    
    logger.info(f"\n感知维度 (11 个维度 + 合成):")
    for idx, dim_name in enumerate(PerceptualMLP.PERCEPTUAL_DIM_NAMES):
        logger.info(f"  {idx+1}. {dim_name}")
    
    # 使用 LOOCV 训练
    logger.info(f"\n开始 LOOCV 训练...")
    results = trainer.train_loocv(X, Y)
    
    logger.info(f"\n训练结果:")
    logger.info(f"  平均相关系数 (跨维度): {results['mean_correlation']:.4f}")
    logger.info(f"  平均 RMSE: {results['mean_rmse']:.4f}")
    
    logger.info(f"\n按维度的性能:")
    for dim_idx, dim_name in enumerate(results['dimension_names']):
        corr = results['correlations'][dim_idx]
        rmse = results['rmse'][dim_idx]
        logger.info(f"  {dim_name}:")
        logger.info(f"    相关系数: {corr:.4f}")
        logger.info(f"    RMSE: {rmse:.4f}")
    
    return results


def demo_full_pipeline():
    """
    演示 4: 完整集成管道。
    """
    logger.info("\n" + "="*70)
    logger.info("演示 4: 完整集成管道")
    logger.info("="*70)
    
    logger.info("\n系统工作流程:")
    logger.info("  1. 加载配对比较数据 (来自听音测试)")
    logger.info("  2. 拟合 Davidson-BT 模型 → BT 分值")
    logger.info("  3. 提取客观音频特征 (IACC、ILD、频谱)")
    logger.info("  4. 使用 LOOCV 训练 MLP 模型")
    logger.info("  5. 评估相关系数和 RMSE")
    logger.info("  6. 保存结果并创建报告")
    
    logger.info("\n示例: 渲染模式比较")
    logger.info("  - 双声道 (参考): 12 个样本")
    logger.info("  - 立体声 (测试): 12 个样本")
    logger.info("  - 每个音频: 30 秒，44.1 kHz，立体声")
    
    logger.info("\n预期发现:")
    logger.info("  - 立体声的 IACC 应该更高 (相关性更强)")
    logger.info("  - ILD 应该因渲染模式而异")
    logger.info("  - MLP 应将特征映射到主观评级")
    logger.info("  - 相关系数通常为 0.3-0.7 对于此任务")
    
    # 运行单个演示
    beta_scores, alpha, bt_model = demo_davidson_bt_model()
    feature_matrix, feature_names = demo_feature_extraction()
    mlp_results = demo_perceptual_mlp()
    
    logger.info("\n" + "="*70)
    logger.info("演示完成")
    logger.info("="*70)


if __name__ == '__main__':
    try:
        demo_full_pipeline()
        logger.info("\n✓ 所有演示已成功完成!")
    except Exception as e:
        logger.error(f"演示过程中出错: {e}", exc_info=True)
        sys.exit(1)
