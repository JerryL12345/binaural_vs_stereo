"""
空间音频感知建模系统 - 主管道
集成 Davidson-BT 模型、特征提取和 MLP 回归。

工作流程:
1. 加载配对比较结果（胜/负/平局矩阵）
2. 计算主观维度的 BT 分值
3. 提取客观音频特征（IACC、ILD、频谱）
4. 使用 LOOCV 训练 MLP 模型
5. 分析预测相关性和 RMSE
"""

import numpy as np
import pandas as pd
import logging
import os
import argparse
from pathlib import Path
from typing import Dict, Tuple
import json

# Import custom modules
from davidson_bt_model import DavidsonBTExtended
from audio_features import AudioFeatureExtractor
from perceptual_mlp import PerceptualMLPTrainer, PerceptualMLP
from visualization import AESVisualization

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SpatialAudioPerceptualSystem:
    """
    Complete system for spatial audio perceptual modeling.
    """
    
    def __init__(
        self,
        audio_dir: str,
        output_dir: str = './results',
        sr: int = 44100,
        device: str = 'cpu'
    ):
        """
        初始化系统。
        
        参数
        -----
        audio_dir : str
            包含音频文件的目录
        output_dir : str
            输出结果的目录
        sr : int
            采样率
        device : str
            'cpu' 或 'cuda'
        """
        self.audio_dir = Path(audio_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.sr = sr
        self.device = device
        
        # 初始化特征提取器（统一使用新版本）
        logger.info("使用统一的音频特征提取器（60+ 维）")
        self.feature_extractor = AudioFeatureExtractor(sr=sr, device=device)
        
        # 结果存储
        self.bt_scores = {}
        self.features = {}
        self.mlp_results = {}
        
        logger.info(f"初始化 SpatialAudioPerceptualSystem")
        logger.info(f"  音频目录: {self.audio_dir}")
        logger.info(f"  输出目录: {self.output_dir}")
        logger.info(f"  设备: {device}")
        logger.info(f"  特征提取器: AudioFeatureExtractor (统一版本)")
    
    def fit_bt_models(
        self,
        comparison_data: Dict[str, np.ndarray]
    ) -> Dict:
        """
        为每个主观维度拟合 Davidson-BT 模型。
        
        参数:
        -----------
        comparison_data : dict
            键: 维度名称
            值: 包含 'win_matrix'、'lose_matrix'、'tie_matrix' 的字典
            
        返回:
        --------
        bt_results : dict
            拟合的 BT 分值和 alpha 参数
        """
        logger.info("\n" + "="*70)
        logger.info("任务 1: DAVIDSON-BT 模型拟合")
        logger.info("="*70)
        
        bt_results = {}
        
        for dim_name, matrices in comparison_data.items():
            logger.info(f"\n为维度拟合 BT 模型: {dim_name}")
            
            n_items = matrices['win_matrix'].shape[0]
            
            # 创建和拟合模型
            model = DavidsonBTExtended(
                n_items=n_items,
                learning_rate=0.01,
                max_iterations=1000,
                device=self.device,
                verbose=True
            )
            
            beta_scores, alpha = model.fit(
                matrices['win_matrix'],
                matrices['lose_matrix'],
                matrices['tie_matrix']
            )
            
            bt_results[dim_name] = {
                'beta_scores': beta_scores,
                'alpha': alpha,
                'n_items': n_items,
                'model': model
            }
            
            # 日志总结
            logger.info(f"  α (平局参数): {alpha:.4f}")
            logger.info(f"  β 范围: [{beta_scores.min():.2f}, {beta_scores.max():.2f}]")
        
        self.bt_scores = bt_results
        return bt_results
    
    def extract_audio_features(
        self,
        audio_files: list,
        is_binaural: bool = True
    ) -> np.ndarray:
        """
        从音频文件中提取客观特征。
        
        参数:
        -----------
        audio_files : list
            音频文件路径列表
        is_binaural : bool
            音频是否为双声道
            
        返回:
        --------
        feature_matrix : np.ndarray (n_samples, n_features)
            提取的特征
        """
        logger.info("\n" + "="*70)
        logger.info("任务 2: 音频特征提取")
        logger.info("="*70)
        
        feature_matrix = self.feature_extractor.extract_batch(audio_files)
        
        self.features = {
            'matrix': feature_matrix,
            'feature_names': self.feature_extractor.feature_names,
            'audio_files': audio_files
        }
        
        logger.info(f"\n特征提取完成")
        logger.info(f"  特征矩阵形状: {feature_matrix.shape}")
        logger.info(f"  特征名称: {self.feature_extractor.feature_names}")
        
        return feature_matrix
    
    def train_perceptual_mlp(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        hidden_dim: int = 16,
        learning_rate: float = 0.001,
        max_epochs: int = 500,
        train_single_dims: bool = False
    ) -> Dict:
        """
        使用 LOOCV 训练 MLP 模型。
        
        参数:
        -----------
        X : np.ndarray
            客观特征
        Y : np.ndarray
            主观 BT 分值
        hidden_dim : int
            隐藏层维度
        learning_rate : float
            学习率
        max_epochs : int
            最大训练周期数
        train_single_dims : bool
            是否训练单个维度模型
            
        返回:
        --------
        results : dict
            LOOCV 结果
        """
        logger.info("\n" + "="*70)
        logger.info("任务 3: MLP 回归 WITH LOOCV")
        logger.info("="*70)
        
        # 创建训练器
        trainer = PerceptualMLPTrainer(
            input_dim=X.shape[1],
            hidden_dim=hidden_dim,
            learning_rate=learning_rate,
            batch_size=4,
            max_epochs=max_epochs,
            device=self.device,
            verbose=True
        )
        
        # 训练联合模型
        logger.info("\n为所有 12 个维度训练联合模型...")
        joint_results = trainer.train_loocv(X, Y)
        
        self.mlp_results['joint'] = joint_results
        
        # 可选：训练单个维度模型
        if train_single_dims:
            logger.info("\n训练单个维度模型...")
            individual_results = {}
            
            for dim_idx, dim_name in enumerate(PerceptualMLP.PERCEPTUAL_DIM_NAMES):
                logger.info(f"  为以下维度训练模型: {dim_name}")
                individual_results[dim_name] = trainer.train_single_dimension(
                    X, Y, dimension_idx=dim_idx, dimension_name=dim_name
                )
            
            self.mlp_results['individual'] = individual_results
        
        return self.mlp_results
    
    def save_results(self) -> None:
        """将所有结果保存到磁盘。"""
        logger.info("\n" + "="*70)
        logger.info("保存结果")
        logger.info("="*70)
        
        # 保存 BT 分值
        if self.bt_scores:
            for dim_name, results in self.bt_scores.items():
                # 清理文件名中的非法字符
                safe_dim_name = dim_name.replace('/', '_').replace('\\', '_')
                scores_df = pd.DataFrame({
                    'item_index': np.arange(len(results['beta_scores'])),
                    'bt_score': results['beta_scores']
                })
                scores_df.to_csv(
                    self.output_dir / f"bt_scores_{safe_dim_name}.csv",
                    index=False
                )
                logger.info(f"已保存 {dim_name} 的 BT 分值")
        
        # 保存特征矩阵
        if self.features:
            np.save(
                self.output_dir / 'feature_matrix.npy',
                self.features['matrix']
            )
            feature_names_df = pd.DataFrame({
                'feature_index': np.arange(len(self.features['feature_names'])),
                'feature_name': self.features['feature_names']
            })
            feature_names_df.to_csv(
                self.output_dir / 'feature_names.csv',
                index=False
            )
            logger.info("已保存特征矩阵和名称")
        
        # 保存 MLP 结果
        if self.mlp_results:
            joint_results = self.mlp_results.get('joint', {})
            
            # 预测
            np.save(
                self.output_dir / 'mlp_predictions.npy',
                joint_results.get('predictions', np.array([]))
            )
            
            # 相关系数和 RMSE
            results_summary = pd.DataFrame({
                'dimension_idx': np.arange(len(joint_results.get('dimension_names', []))),
                'dimension_name': joint_results.get('dimension_names', []),
                'correlation': joint_results.get('correlations', []),
                'rmse': joint_results.get('rmse', [])
            })
            results_summary.to_csv(
                self.output_dir / 'mlp_results_summary.csv',
                index=False
            )
            
            # 摘要统计
            summary_stats = {
                'mean_correlation': float(joint_results.get('mean_correlation', 0)),
                'mean_rmse': float(joint_results.get('mean_rmse', 0)),
                'n_samples': int(joint_results['predictions'].shape[0]),
                'n_dimensions': int(joint_results['predictions'].shape[1])
            }
            
            # 保存注意力权重（特征重要性）
            if 'feature_importance' in joint_results:
                feature_names = list(self.features['feature_names'])
                
                # ========== 导出全局特征重要性 ==========
                feature_importance_df = pd.DataFrame({
                    'feature_index': np.arange(len(feature_names)),
                    'feature_name': feature_names,
                    'importance': joint_results['feature_importance']
                })
                feature_importance_df = feature_importance_df.sort_values('importance', ascending=False)
                feature_importance_df.to_csv(
                    self.output_dir / 'feature_importance.csv',
                    index=False
                )
                logger.info("已保存全局特征重要性（注意力权重）")
                
                # ========== 【新增】导出维度级特征重要性 ==========
                if 'dimension_feature_importance' in joint_results:
                    dim_importance = joint_results['dimension_feature_importance']  # (n_dims, n_features)
                    dimension_names = joint_results.get('dimension_names', [f'dim_{i}' for i in range(dim_importance.shape[0])])
                    
                    # 创建维度×特征的矩阵
                    dim_feature_importance_df = pd.DataFrame(
                        dim_importance,
                        columns=feature_names,
                        index=dimension_names
                    )
                    dim_feature_importance_df.to_csv(
                        self.output_dir / 'dimension_feature_importance.csv'
                    )
                    logger.info(f"已保存维度级特征重要性（{dim_importance.shape[0]}×{dim_importance.shape[1]}矩阵）")
            
            # 导出每个信号的所有客观特征值
            if 'matrix' in self.features:
                features_df = pd.DataFrame(
                    self.features['matrix'],
                    columns=self.features.get('feature_names', [f'feature_{i}' for i in range(self.features['matrix'].shape[1])])
                )
                features_df.to_csv(
                    self.output_dir / 'objective_features_all_samples.csv',
                    index=False
                )
                logger.info(f"已导出客观特征值：{features_df.shape[0]} 个样本 × {features_df.shape[1]} 个特征")
            
            with open(self.output_dir / 'mlp_summary.json', 'w') as f:
                json.dump(summary_stats, f, indent=2)
            
            logger.info("已保存 MLP 结果")
        
        logger.info(f"所有结果已保存到 {self.output_dir}")
    
    def generate_publication_figures(
        self,
        predictions: np.ndarray,
        actuals: np.ndarray,
        correlations: np.ndarray,
        rmse_values: np.ndarray
    ):
        """
        生成AES论文发表级图表。
        
        参数:
        -----------
        predictions : np.ndarray
            MLP预测值 (n_samples, n_dimensions)
        actuals : np.ndarray
            实际BT分值 (n_samples, n_dimensions)
        correlations : np.ndarray
            每个维度的Pearson相关系数
        rmse_values : np.ndarray
            每个维度的RMSE
        """
        logger.info("\n" + "="*70)
        logger.info("生成论文发表级可视化")
        logger.info("="*70)
        
        # 初始化可视化器
        visualizer = AESVisualization(
            output_dir=str(self.output_dir / 'figures')
        )
        
        # 提取特征矩阵与名称（优先使用实际提取的名称）
        feature_matrix = None
        feature_names = [
            'IACC_mean', 'IACC_std',
            'ILD_mean', 'ILD_std',
            'Centroid_mean', 'Centroid_std',
            'Flatness_mean', 'Flatness_std'
        ]

        if self.features:
            feature_matrix = self.features.get('matrix')
            feature_names = self.features.get('feature_names', feature_names)

        # 维度名称（若 mlp_results 中存在则使用，否则回退到默认常量）
        joint = self.mlp_results.get('joint', {})
        dimension_names = joint.get('dimension_names', PerceptualMLP.PERCEPTUAL_DIM_NAMES)

        # 准备完整的结果字典传给 generate_all_figures
        system_results = {
            'bt_scores': self.bt_scores,
            'features': feature_matrix,
            'predictions': predictions,
            'actuals': actuals,
            'correlations': correlations,
            'rmse_values': rmse_values,
            'feature_names': feature_names,
            'dimension_names': dimension_names
        }
        
        # 生成所有图表
        visualizer.generate_all_figures(system_results)
        
        # 生成特征重要性图（如果有注意力权重）
        if 'feature_importance' in joint:
            logger.info("生成特征重要性可视化...")
            visualizer.plot_feature_importance_attention(
                feature_importance=joint['feature_importance'],
                feature_names=feature_names,
                top_k=min(20, len(feature_names)),
                save_name='feature_importance.pdf'
            )
            
            # 生成每个维度的注意力权重可视化（11张）
            logger.info("生成11个主观维度的注意力权重可视化...")
            visualizer.plot_per_dimension_attention_weights(
                attention_weights=joint.get('attention_weights', np.ones((len(predictions), len(feature_names)))),
                feature_names=feature_names,
                dimension_names=dimension_names,
                top_k=15,
                figsize=(14, 10)
            )
            
            # 【新增 V3.2.0】生成维度级特征重要性可视化（如果存在独立的维度级注意力权重）
            if 'dimension_feature_importance' in joint:
                logger.info("【V3.2.0】生成维度级独立特征重要性可视化（11张）...")
                visualizer.plot_dimension_wise_feature_importance(
                    dimension_feature_importance=joint['dimension_feature_importance'],
                    feature_names=feature_names,
                    dimension_names=dimension_names,
                    top_k=15,
                    save_prefix='dimension_wise_importance'
                )
                
                logger.info("【V3.2.0】生成维度级特征重要性热图...")
                visualizer.plot_dimension_feature_heatmap(
                    dimension_feature_importance=joint['dimension_feature_importance'],
                    feature_names=feature_names,
                    dimension_names=dimension_names,
                    top_k_features=20,
                    save_name='dimension_wise_importance_heatmap.pdf'
                )
            
            # 生成所有维度特征重要性热图
            logger.info("生成维度特征重要性热图...")
            visualizer.plot_all_dimensions_heatmap(
                feature_importance=joint['feature_importance'],
                feature_names=feature_names,
                dimension_names=dimension_names,
                save_name='dimensions_feature_importance_heatmap.pdf'
            )
            logger.info("✓ 特征重要性图已生成")
        
        logger.info("论文图表生成完成！")


def load_comparison_matrices(csv_path: str, n_items: int) -> Dict:
    """
    从 CSV 文件加载配对比较矩阵。
    
    参数:
    -----------
    csv_path : str
        CSV 文件路径，包含比较结果
    n_items : int
        样本数量
        
    返回:
    --------
    comparison_data : dict
        每个维度的 (win_matrix, lose_matrix, tie_matrix)
    """
    logger.info(f"从 {csv_path} 加载配对比较数据...")
    
    # 读取 CSV 文件
    df = pd.read_csv(csv_path)
    
    comparison_data = {}
    
    # 假设 CSV 格式: dimension, sample_i, sample_j, result (win/lose/tie)
    for dim_name in PerceptualMLP.PERCEPTUAL_DIM_NAMES:
        win_matrix = np.zeros((n_items, n_items))
        lose_matrix = np.zeros((n_items, n_items))
        tie_matrix = np.zeros((n_items, n_items))
        
        dim_data = df[df['dimension'] == dim_name]
        
        for _, row in dim_data.iterrows():
            i = int(row['sample_i'])
            j = int(row['sample_j'])
            result = row['result'].lower()
            
            if i < n_items and j < n_items:
                if result == 'win':
                    win_matrix[i, j] += 1
                elif result == 'lose':
                    lose_matrix[i, j] += 1
                elif result == 'tie':
                    tie_matrix[i, j] += 1
        
        comparison_data[dim_name] = {
            'win_matrix': win_matrix,
            'lose_matrix': lose_matrix,
            'tie_matrix': tie_matrix
        }
    
    logger.info(f"已加载 {len(comparison_data)} 个维度的比较数据")
    return comparison_data


def main():
    """主程序入口"""
    parser = argparse.ArgumentParser(
        description='空间音频感知建模系统 - 完整分析流程'
    )
    parser.add_argument(
        '--audio-dir',
        type=str,
        required=True,
        help='音频文件所在的目录'
    )
    parser.add_argument(
        '--comparison-file',
        type=str,
        required=True,
        help='配对比较数据 CSV 文件 (dimension, sample_i, sample_j, result)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./results',
        help='结果输出目录'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda'],
        help='计算设备'
    )
    parser.add_argument(
        '--sample-count',
        type=int,
        default=24,
        help='音频样本总数'
    )
    
    args = parser.parse_args()
    
    logger.info("="*70)
    logger.info("空间音频感知建模系统 - 生产版本")
    logger.info("="*70)
    logger.info(f"\n配置：")
    logger.info(f"  音频目录: {args.audio_dir}")
    logger.info(f"  比较数据: {args.comparison_file}")
    logger.info(f"  输出目录: {args.output_dir}")
    logger.info(f"  计算设备: {args.device}")
    
    # 初始化系统
    system = SpatialAudioPerceptualSystem(
        audio_dir=args.audio_dir,
        output_dir=args.output_dir,
        device=args.device
    )
    
    # 加载配对比较数据
    comparison_data = load_comparison_matrices(args.comparison_file, args.sample_count)
    
    # 拟合 BT 模型
    bt_results = system.fit_bt_models(comparison_data)
    
    # 从 BT 模型结果提取分值矩阵 (n_samples, 12)
    Y_bt = np.array([
        bt_results[dim_name]['beta_scores']
        for dim_name in PerceptualMLP.PERCEPTUAL_DIM_NAMES
    ]).T
    
    # 提取音频特征
    audio_files = sorted(list(Path(args.audio_dir).glob('*.wav')))
    if len(audio_files) < args.sample_count:
        logger.error(f"音频文件不足：期望 {args.sample_count}，实际 {len(audio_files)}")
        return
    
    X_features = system.extract_audio_features(
        audio_files[:args.sample_count],
        is_binaural=True
    )
    
    # 训练 MLP 模型
    mlp_results = system.train_perceptual_mlp(
        X=X_features,
        Y=Y_bt,
        hidden_dim=16,
        learning_rate=0.001,
        max_epochs=500,
        train_single_dims=False
    )
    
    # 保存结果
    system.save_results()
    
    # 生成发表级图表
    logger.info("\n" + "="*70)
    logger.info("生成论文发表级可视化")
    logger.info("="*70)
    
    system.generate_publication_figures(
        predictions=mlp_results['joint']['predictions'],
        actuals=mlp_results['joint']['actual'],
        correlations=mlp_results['joint']['correlations'],
        rmse_values=mlp_results['joint']['rmse']
    )
    
    logger.info("\n" + "="*70)
    logger.info("系统管道完成！")
    logger.info("="*70)
    logger.info(f"结果保存在: {system.output_dir}")
    logger.info(f"图表保存在: {system.output_dir / 'figures'}")


if __name__ == '__main__':
    main()
