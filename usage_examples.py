"""
完整使用示例
展示如何使用完整系统处理真实数据
"""

import numpy as np
import pandas as pd
import logging
from pathlib import Path

from davidson_bt_model import DavidsonBTExtended
from audio_features import AudioFeatureExtractor
from perceptual_mlp import PerceptualMLPTrainer, PerceptualMLP
from data_utils import ComparisonDataManager, BehaviorDataManager
from main_pipeline import SpatialAudioPerceptualSystem
from config import SystemConfig

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def example_1_minimal_workflow():
    """
    示例 1: 最小化工作流
    展示系统的基本使用方法
    """
    logger.info("\n" + "="*70)
    logger.info("EXAMPLE 1: MINIMAL WORKFLOW")
    logger.info("="*70)
    
    # 生成合成数据
    np.random.seed(42)
    n_samples = 24
    
    # 1. 生成配对比较数据
    comparison_data = {}
    for dim_idx, dim_name in enumerate(PerceptualMLP.PERCEPTUAL_DIM_NAMES):
        # 根据维度索引生成略微不同的矩阵
        win_matrix = np.random.poisson(2 + dim_idx * 0.1, (n_samples, n_samples))
        lose_matrix = np.random.poisson(2 + dim_idx * 0.1, (n_samples, n_samples))
        tie_matrix = np.random.poisson(1, (n_samples, n_samples))
        
        np.fill_diagonal(win_matrix, 0)
        np.fill_diagonal(lose_matrix, 0)
        np.fill_diagonal(tie_matrix, 0)
        
        comparison_data[dim_name] = {
            'win_matrix': win_matrix,
            'lose_matrix': lose_matrix,
            'tie_matrix': tie_matrix
        }
    
    logger.info(f"Generated comparison data for {len(comparison_data)} dimensions")
    
    # 2. 拟合 BT 模型
    logger.info("\nFitting BT models...")
    bt_results = {}
    bt_scores_array = []
    
    for dim_name, matrices in comparison_data.items():
        model = DavidsonBTExtended(
            n_items=n_samples,
            learning_rate=0.01,
            max_iterations=500,
            verbose=False
        )
        
        beta_scores, alpha = model.fit(
            matrices['win_matrix'],
            matrices['lose_matrix'],
            matrices['tie_matrix']
        )
        
        bt_results[dim_name] = {
            'beta_scores': beta_scores,
            'alpha': alpha
        }
        bt_scores_array.append(beta_scores)
    
    Y_bt = np.array(bt_scores_array).T  # (n_samples, n_dimensions)
    logger.info(f"BT scores shape: {Y_bt.shape}")
    
    # 3. 提取客观特征
    logger.info("\nExtracting objective features...")
    np.random.seed(42)
    X_features = np.random.randn(n_samples, 8) * 10 + 50
    
    feature_names = [
        'iacc_mean', 'iacc_std',
        'ild_mean', 'ild_std',
        'spec_centroid_mean', 'spec_centroid_std',
        'spec_flatness_mean', 'spec_flatness_std'
    ]
    logger.info(f"Features shape: {X_features.shape}")
    
    # 4. 训练 MLP 模型 (LOOCV)
    logger.info("\nTraining MLP with LOOCV...")
    trainer = PerceptualMLPTrainer(
        input_dim=X_features.shape[1],
        hidden_dim=16,
        learning_rate=0.001,
        batch_size=4,
        max_epochs=100,
        device='cpu',
        verbose=False
    )
    
    results = trainer.train_loocv(X_features, Y_bt)
    
    # 5. 分析结果
    logger.info("\nResults:")
    logger.info(f"  Mean Correlation: {results['mean_correlation']:.4f}")
    logger.info(f"  Mean RMSE: {results['mean_rmse']:.4f}")
    
    logger.info("\nPer-dimension correlations:")
    for dim_idx, (dim_name, corr, rmse) in enumerate(zip(
        results['dimension_names'],
        results['correlations'],
        results['rmse']
    )):
        logger.info(f"  {dim_name}: r={corr:.4f}, RMSE={rmse:.4f}")
    
    return results


def example_2_single_dimension_training():
    """
    示例 2: 为单个维度训练模型
    展示如何针对特定感知维度构建定制模型
    """
    logger.info("\n" + "="*70)
    logger.info("EXAMPLE 2: SINGLE DIMENSION TRAINING")
    logger.info("="*70)
    
    # 生成数据
    np.random.seed(42)
    n_samples = 24
    
    # 为 'Brightness' 维度生成数据
    X_features = np.random.randn(n_samples, 8) * 10 + 50
    Y_brightness = np.random.uniform(0, 100, (n_samples, 1))
    
    # 添加一些特征相关性
    Y_brightness[:, 0] += X_features[:, 4] * 0.3  # Correlate with spec_centroid_mean
    
    logger.info(f"Features shape: {X_features.shape}")
    logger.info(f"Brightness scores shape: {Y_brightness.shape}")
    
    # 训练单维度模型
    trainer = PerceptualMLPTrainer(
        input_dim=X_features.shape[1],
        hidden_dim=16,
        learning_rate=0.001,
        batch_size=4,
        max_epochs=100,
        device='cpu',
        verbose=False
    )
    
    logger.info("\nTraining model for Brightness dimension...")
    results = trainer.train_loocv(
        X_features,
        Y_brightness,
        dimension_names=['Brightness']
    )
    
    logger.info(f"\nBrightness Model Results:")
    logger.info(f"  Correlation: {results['correlations'][0]:.4f}")
    logger.info(f"  RMSE: {results['rmse'][0]:.4f}")
    
    return results


def example_3_compare_rendering_modes():
    """
    示例 3: 比较不同渲染模式
    展示如何分析双耳 vs 立体声的差异
    """
    logger.info("\n" + "="*70)
    logger.info("EXAMPLE 3: COMPARE RENDERING MODES")
    logger.info("="*70)
    
    np.random.seed(42)
    n_samples_per_mode = 12
    
    # 为两种渲染模式生成特征
    X_binaural = np.random.randn(n_samples_per_mode, 8) * 10 + 50
    X_stereo = np.random.randn(n_samples_per_mode, 8) * 10 + 50
    
    # 模拟两种模式的特征差异
    X_binaural[:, 0] -= 5  # Binaural: lower IACC
    X_stereo[:, 0] += 5    # Stereo: higher IACC
    
    X_binaural[:, 1] -= 3  # Binaural: ILD variation lower
    X_stereo[:, 1] += 3    # Stereo: ILD variation higher
    
    logger.info(f"\nBinaural features:")
    logger.info(f"  IACC mean: {X_binaural[:, 0].mean():.2f}")
    logger.info(f"  ILD mean: {X_binaural[:, 1].mean():.2f}")
    
    logger.info(f"\nStereo features:")
    logger.info(f"  IACC mean: {X_stereo[:, 0].mean():.2f}")
    logger.info(f"  ILD mean: {X_stereo[:, 1].mean():.2f}")
    
    # 分析差异
    feature_names = [
        'IACC', 'ILD', 'Spec Centroid', 'Spec Flatness',
        'RMS Energy', 'Feature6', 'Feature7', 'Feature8'
    ]
    
    logger.info("\nFeature Differences (Stereo - Binaural):")
    X_combined = np.vstack([X_binaural, X_stereo])
    for feat_idx, feat_name in enumerate(feature_names):
        binaural_mean = X_binaural[:, feat_idx].mean()
        stereo_mean = X_stereo[:, feat_idx].mean()
        diff = stereo_mean - binaural_mean
        logger.info(f"  {feat_name}: {diff:+.2f}")


def example_4_analysis_and_visualization():
    """
    示例 4: 结果分析和可视化准备
    展示如何处理和分析模型输出
    """
    logger.info("\n" + "="*70)
    logger.info("EXAMPLE 4: ANALYSIS AND VISUALIZATION PREPARATION")
    logger.info("="*70)
    
    # 生成示例结果
    results = example_1_minimal_workflow()
    
    # 创建结果 DataFrame
    n_samples = results['predictions'].shape[0]
    n_dims = results['predictions'].shape[1]
    
    results_df = pd.DataFrame({
        'sample_id': np.arange(n_samples),
    })
    
    # 添加预测值
    for dim_idx, dim_name in enumerate(results['dimension_names']):
        results_df[f'pred_{dim_name}'] = results['predictions'][:, dim_idx]
        results_df[f'actual_{dim_name}'] = results['actual'][:, dim_idx]
    
    # 添加维度级别的性能指标
    performance_df = pd.DataFrame({
        'dimension': results['dimension_names'],
        'correlation': results['correlations'],
        'rmse': results['rmse']
    })
    
    logger.info("\nResults Summary (first 5 samples):")
    logger.info(results_df.head())
    
    logger.info("\nPer-Dimension Performance:")
    logger.info(performance_df)
    
    # 识别性能最好和最差的维度
    best_dim_idx = np.argmax(results['correlations'])
    worst_dim_idx = np.argmin(results['correlations'])
    
    logger.info(f"\nBest performing dimension: {results['dimension_names'][best_dim_idx]}")
    logger.info(f"  Correlation: {results['correlations'][best_dim_idx]:.4f}")
    logger.info(f"  RMSE: {results['rmse'][best_dim_idx]:.4f}")
    
    logger.info(f"\nWorst performing dimension: {results['dimension_names'][worst_dim_idx]}")
    logger.info(f"  Correlation: {results['correlations'][worst_dim_idx]:.4f}")
    logger.info(f"  RMSE: {results['rmse'][worst_dim_idx]:.4f}")
    
    # 计算统计信息
    logger.info(f"\nOverall Statistics:")
    logger.info(f"  Mean Correlation: {results['mean_correlation']:.4f}")
    logger.info(f"  Std Correlation: {np.std(results['correlations']):.4f}")
    logger.info(f"  Mean RMSE: {results['mean_rmse']:.4f}")
    logger.info(f"  Std RMSE: {np.std(results['rmse']):.4f}")
    
    return results_df, performance_df


def example_5_hyperparameter_tuning():
    """
    示例 5: 超参数调优
    展示如何进行网格搜索优化
    """
    logger.info("\n" + "="*70)
    logger.info("EXAMPLE 5: HYPERPARAMETER TUNING")
    logger.info("="*70)
    
    # 生成数据
    np.random.seed(42)
    n_samples = 24
    X_features = np.random.randn(n_samples, 8) * 10 + 50
    Y_scores = np.random.uniform(0, 100, (n_samples, 12))
    
    # 超参数网格
    hidden_dims = [8, 16, 32]
    learning_rates = [0.001, 0.01]
    
    logger.info("\nSearching hyperparameters...")
    logger.info(f"  Hidden dims: {hidden_dims}")
    logger.info(f"  Learning rates: {learning_rates}")
    
    results_grid = []
    
    for hidden_dim in hidden_dims:
        for lr in learning_rates:
            logger.info(f"\nTraining with hidden_dim={hidden_dim}, lr={lr}")
            
            trainer = PerceptualMLPTrainer(
                input_dim=X_features.shape[1],
                hidden_dim=hidden_dim,
                learning_rate=lr,
                batch_size=4,
                max_epochs=50,
                device='cpu',
                verbose=False
            )
            
            results = trainer.train_loocv(X_features, Y_scores)
            
            results_grid.append({
                'hidden_dim': hidden_dim,
                'learning_rate': lr,
                'mean_correlation': results['mean_correlation'],
                'mean_rmse': results['mean_rmse']
            })
            
            logger.info(f"  Mean Correlation: {results['mean_correlation']:.4f}")
            logger.info(f"  Mean RMSE: {results['mean_rmse']:.4f}")
    
    # 查找最优超参数
    grid_df = pd.DataFrame(results_grid)
    best_idx = grid_df['mean_correlation'].idxmax()
    best_params = grid_df.loc[best_idx]
    
    logger.info(f"\nBest Hyperparameters:")
    logger.info(f"  Hidden Dim: {best_params['hidden_dim']}")
    logger.info(f"  Learning Rate: {best_params['learning_rate']}")
    logger.info(f"  Mean Correlation: {best_params['mean_correlation']:.4f}")


if __name__ == '__main__':
    logger.info("SPATIAL AUDIO PERCEPTUAL MODELING - USAGE EXAMPLES\n")
    
    # 运行所有示例
    example_1_minimal_workflow()
    example_2_single_dimension_training()
    example_3_compare_rendering_modes()
    results_df, performance_df = example_4_analysis_and_visualization()
    example_5_hyperparameter_tuning()
    
    logger.info("\n" + "="*70)
    logger.info("ALL EXAMPLES COMPLETED")
    logger.info("="*70)
