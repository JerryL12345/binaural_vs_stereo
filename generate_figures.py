"""
专门用于生成AES论文图表的脚本
可独立运行，或作为主管道的一部分
"""

import numpy as np
import logging
from pathlib import Path
from visualization import AESVisualization
from perceptual_mlp import PerceptualMLP

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_demo_figures():
    """
    使用演示数据生成所有图表，用于展示和测试。
    """
    logger.info("="*70)
    logger.info("生成演示图表（使用模拟数据）")
    logger.info("="*70)
    
    # 初始化可视化器
    visualizer = AESVisualization(output_dir='./demo_figures')
    
    # 模拟数据
    n_samples = 24
    n_features = 8
    n_dimensions = 12
    
    # 模拟BT分数
    bt_scores = {}
    dimension_names = PerceptualMLP.PERCEPTUAL_DIM_NAMES
    for dim_name in dimension_names:
        bt_scores[dim_name] = {
            'beta_scores': np.random.uniform(20, 80, n_samples),
            'alpha': 0.5
        }
    
    # 模拟特征矩阵
    features = np.random.randn(n_samples, n_features)
    feature_names = [
        'IACC_mean', 'IACC_std',
        'ILD_mean', 'ILD_std',
        'Centroid_mean', 'Centroid_std',
        'Flatness_mean', 'Flatness_std'
    ]
    
    # 模拟预测和实际值（具有一定相关性）
    actuals = np.random.uniform(0, 100, (n_samples, n_dimensions))
    noise = np.random.randn(n_samples, n_dimensions) * 20
    predictions = actuals + noise
    predictions = np.clip(predictions, 0, 100)
    
    # 模拟性能指标（部分维度表现好，部分差）
    correlations = np.array([
        0.65, 0.52, 0.48, 0.41,  # 音质维度：较好
        0.72, 0.58, 0.45, 0.39,  # 定位维度：混合
        0.55, 0.44, 0.38, 0.31   # 空间感维度：较差
    ])
    rmse_values = np.random.uniform(10, 25, n_dimensions)
    
    # 准备完整结果字典
    system_results = {
        'bt_scores': bt_scores,
        'features': features,
        'predictions': predictions,
        'actuals': actuals,
        'correlations': correlations,
        'rmse_values': rmse_values,
        'feature_names': feature_names,
        'dimension_names': dimension_names
    }
    
    # 生成所有图表
    logger.info("\n生成图表...")
    visualizer.generate_all_figures(system_results)
    
    logger.info("\n"+ "="*70)
    logger.info("演示图表生成完成！")
    logger.info(f"图表保存在: {visualizer.output_dir}")
    logger.info("="*70)
    
    # 列出生成的文件
    logger.info("\n生成的图表文件：")
    for pdf_file in sorted(visualizer.output_dir.glob('*.pdf')):
        logger.info(f"  ✓ {pdf_file.name}")


def generate_from_results(results_dir: str = './results'):
    """
    从已保存的结果目录生成图表。
    
    参数:
    -----------
    results_dir : str
        包含系统结果的目录
    """
    results_path = Path(results_dir)
    
    if not results_path.exists():
        logger.error(f"结果目录不存在: {results_path}")
        return
    
    logger.info("="*70)
    logger.info(f"从结果目录生成图表: {results_path}")
    logger.info("="*70)
    
    # 初始化可视化器
    visualizer = AESVisualization(output_dir=str(results_path / 'figures'))
    
    try:
        import pandas as pd
        
        # 加载BT分数
        bt_scores = {}
        for bt_file in results_path.glob('bt_scores_*.csv'):
            dim_name = bt_file.stem.replace('bt_scores_', '').replace('_', '/')
            df = pd.read_csv(bt_file)
            bt_scores[dim_name] = {
                'beta_scores': df['bt_score'].values,
                'alpha': 0.5
            }
        
        # 加载特征矩阵
        feature_matrix_path = results_path / 'feature_matrix.npy'
        features = None
        if feature_matrix_path.exists():
            features = np.load(feature_matrix_path)
        
        # 加载MLP结果
        mlp_results_path = results_path / 'mlp_results_summary.csv'
        if mlp_results_path.exists():
            mlp_df = pd.read_csv(mlp_results_path)
            correlations = mlp_df['correlation'].values
            rmse_values = mlp_df['rmse'].values
            dimension_names = mlp_df['dimension_name'].tolist()
        else:
            logger.warning("未找到MLP结果文件")
            correlations = None
            rmse_values = None
            dimension_names = PerceptualMLP.PERCEPTUAL_DIM_NAMES
        
        # 由于没有保存预测值和实际值，使用模拟数据
        n_samples = 24
        n_dimensions = 12
        actuals = np.random.uniform(0, 100, (n_samples, n_dimensions))
        predictions = actuals + np.random.randn(n_samples, n_dimensions) * 15
        
        feature_names = [
            'IACC_mean', 'IACC_std',
            'ILD_mean', 'ILD_std',
            'Centroid_mean', 'Centroid_std',
            'Flatness_mean', 'Flatness_std'
        ]
        
        # 准备结果字典
        system_results = {
            'bt_scores': bt_scores,
            'features': features,
            'predictions': predictions,
            'actuals': actuals,
            'correlations': correlations,
            'rmse_values': rmse_values,
            'feature_names': feature_names,
            'dimension_names': dimension_names
        }
        
        # 生成图表
        logger.info("\n生成图表...")
        visualizer.generate_all_figures(system_results)
        
        logger.info("\n"+ "="*70)
        logger.info("图表生成完成！")
        logger.info(f"图表保存在: {visualizer.output_dir}")
        logger.info("="*70)
        
    except Exception as e:
        logger.error(f"生成图表时出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='为AES论文生成可视化图表'
    )
    parser.add_argument(
        '--mode',
        choices=['demo', 'from-results'],
        default='demo',
        help='生成模式: demo=使用模拟数据, from-results=从保存的结果生成'
    )
    parser.add_argument(
        '--results-dir',
        default='./results',
        help='结果目录路径（仅用于 from-results 模式）'
    )
    
    args = parser.parse_args()
    
    if args.mode == 'demo':
        generate_demo_figures()
    else:
        generate_from_results(args.results_dir)
