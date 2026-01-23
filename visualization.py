"""
可视化模块 - 用于 AES 论文发表
生成高质量的学术级图表，展示空间音频感知建模结果。
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

logger = logging.getLogger(__name__)

# 设置论文级绘图风格
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'


class AESVisualization:
    """
    为 AES 论文生成专业学术图表。
    """
    
    def __init__(self, output_dir: str = './figures'):
        """
        初始化可视化器。
        
        参数:
        -----------
        output_dir : str
            保存图表的目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"可视化输出目录: {self.output_dir}")
    
    def plot_bt_scores_comparison(
        self,
        bt_scores: Dict[str, np.ndarray],
        save_name: str = 'bt_scores_comparison.pdf'
    ):
        """
        图1: BT分值的双耳vs立体声对比（箱型图）
        
        参数:
        -----------
        bt_scores : dict
            键为维度名称，值为BT分值数组
        """
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        axes = axes.flatten()
        
        # 选择4个关键维度展示
        key_dimensions = [
            'Localization Precision',
            'Envelopment/Immersion', 
            'Source Width',
            'Clarity'
        ]
        
        for idx, dim_name in enumerate(key_dimensions):
            if dim_name in bt_scores:
                # 提取分值（bt_scores[dim_name] 是字典，包含 'beta_scores' 键）
                scores_dict = bt_scores[dim_name]
                if isinstance(scores_dict, dict) and 'beta_scores' in scores_dict:
                    scores = scores_dict['beta_scores']
                else:
                    scores = scores_dict
                
                # 模拟双耳和立体声的差异（实际应用中从数据中提取）
                n_samples = len(scores)
                binaural_scores = scores[:n_samples//2]
                stereo_scores = scores[n_samples//2:]
                
                ax = axes[idx]
                positions = [1, 2]
                data = [binaural_scores, stereo_scores]
                
                bp = ax.boxplot(data, positions=positions, widths=0.6,
                               patch_artist=True,
                               boxprops=dict(facecolor='lightblue', alpha=0.7),
                               medianprops=dict(color='red', linewidth=2),
                               whiskerprops=dict(linewidth=1.5),
                               capprops=dict(linewidth=1.5))
                
                ax.set_xticks(positions)
                ax.set_xticklabels(['Binaural', 'Stereo'])
                ax.set_ylabel('BT Score [0-100]')
                ax.set_title(dim_name, fontweight='bold')
                ax.grid(axis='y', alpha=0.3, linestyle='--')
                ax.set_ylim([0, 105])
        
        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, format='pdf')
        logger.info(f"已保存: {save_name}")
        plt.close()
    
    def plot_feature_correlation_matrix(
        self,
        features: np.ndarray,
        feature_names: List[str],
        save_name: str = 'feature_correlation_heatmap.pdf'
    ):
        """
        图2: 音频特征相关性热图
        
        参数:
        -----------
        features : np.ndarray
            特征矩阵 (n_samples, n_features)
        feature_names : list
            特征名称列表
        """
        # 计算相关矩阵
        corr_matrix = np.corrcoef(features.T)
        
        fig, ax = plt.subplots(figsize=(8, 7))
        
        # 使用seaborn绘制热图
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f',
                   cmap='RdBu_r', center=0, vmin=-1, vmax=1,
                   square=True, linewidths=0.5,
                   xticklabels=feature_names,
                   yticklabels=feature_names,
                   cbar_kws={'label': 'Pearson Correlation'},
                   ax=ax)
        
        ax.set_title('Audio Feature Correlation Matrix', 
                    fontweight='bold', pad=15)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.savefig(self.output_dir / save_name, format='pdf')
        logger.info(f"已保存: {save_name}")
        plt.close()
    
    def plot_prediction_vs_actual(
        self,
        predictions: np.ndarray,
        actuals: np.ndarray,
        dimension_names: List[str],
        save_name: str = 'prediction_accuracy.pdf'
    ):
        """
        图3: MLP预测值 vs 实际BT分值（散点图矩阵）
        
        参数:
        -----------
        predictions : np.ndarray
            预测值 (n_samples, n_dimensions)
        actuals : np.ndarray
            实际值 (n_samples, n_dimensions)
        dimension_names : list
            维度名称
        """
        # 选择6个代表性维度（动态调整以避免索引越界）
        n_total_dims = predictions.shape[1]
        if n_total_dims >= 12:
            selected_dims = [0, 4, 5, 7, 8, 11]  # 原始 12 维配置
        else:
            # 对于 11 维，选择均匀分布的 6 个维度
            step = max(1, n_total_dims // 6)
            selected_dims = [i * step for i in range(6) if i * step < n_total_dims]
            # 如果不足 6 个，补充到 6 个
            while len(selected_dims) < 6 and len(selected_dims) < n_total_dims:
                selected_dims.append(len(selected_dims))
            selected_dims = selected_dims[:6]
        
        n_dims = len(selected_dims)
        
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        axes = axes.flatten()
        
        for idx, dim_idx in enumerate(selected_dims):
            ax = axes[idx]
            y_pred = predictions[:, dim_idx]
            y_true = actuals[:, dim_idx]
            
            # 散点图
            ax.scatter(y_true, y_pred, alpha=0.6, s=50, 
                      edgecolors='k', linewidths=0.5)
            
            # 理想拟合线 (y=x)
            min_val = min(y_true.min(), y_pred.min())
            max_val = max(y_true.max(), y_pred.max())
            ax.plot([min_val, max_val], [min_val, max_val], 
                   'r--', linewidth=2, label='Perfect fit')
            
            # 计算相关系数和RMSE
            corr = np.corrcoef(y_true, y_pred)[0, 1]
            rmse = np.sqrt(np.mean((y_true - y_pred)**2))
            
            # 添加统计信息
            ax.text(0.05, 0.95, f'r = {corr:.3f}\nRMSE = {rmse:.2f}',
                   transform=ax.transAxes, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            ax.set_xlabel('Actual BT Score')
            ax.set_ylabel('Predicted Score')
            ax.set_title(dimension_names[dim_idx], fontweight='bold')
            ax.grid(alpha=0.3, linestyle='--')
            ax.legend(loc='lower right')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, format='pdf')
        logger.info(f"已保存: {save_name}")
        plt.close()

    def plot_prediction_grid(
        self,
        predictions: np.ndarray,
        actuals: np.ndarray,
        dimension_names: List[str],
        save_name: str = 'prediction_grid.pdf'
    ):
        """
        生成 4x3 布局的 11 子图散点图，包含 y=x 参考线与线性回归线。
        超出 11 的维度不绘制，12 宫格剩余格子置空。
        """
        n_dims = predictions.shape[1]
        n_dims_plot = min(12, n_dims)

        fig, axes = plt.subplots(4, 3, figsize=(12, 12), sharex=False, sharey=False)
        axes = axes.flatten()

        global_min = float(min(np.min(predictions), np.min(actuals)))
        global_max = float(max(np.max(predictions), np.max(actuals)))

        for i in range(n_dims_plot):
            ax = axes[i]
            x = actuals[:, i]
            y = predictions[:, i]

            # 散点
            ax.scatter(x, y, s=18, color="#1f77b4", alpha=0.8, edgecolors='none')

            # y=x 参考线
            ax.plot([global_min, global_max], [global_min, global_max], color="#888888", linestyle='--', linewidth=1)

            # 线性回归线
            a, b = np.polyfit(x, y, 1)
            x_line = np.array([global_min, global_max])
            y_line = a * x_line + b
            ax.plot(x_line, y_line, color="#d62728", linewidth=1)

            ax.set_title(dimension_names[i] if i < len(dimension_names) else f"Dim {i+1}", fontsize=10)
            ax.set_xlabel('BT Actual')
            ax.set_ylabel('MLP Pred')
            ax.grid(True, alpha=0.3, linestyle='--')

        # 关闭剩余子图（保持 4x3 布局外观）
        for j in range(n_dims_plot, 12):
            axes[j].axis('off')

        fig.suptitle('Perceptual Mapping: Predictions vs Actuals (Grid)', fontsize=12)
        fig.tight_layout(rect=[0, 0.03, 1, 0.97])

        plt.savefig(self.output_dir / save_name, format='pdf')
        logger.info(f"已保存: {save_name}")
        plt.close()
    
    def plot_dimension_performance_bar(
        self,
        correlations: np.ndarray,
        rmse_values: np.ndarray,
        dimension_names: List[str],
        save_name: str = 'dimension_performance.pdf'
    ):
        """
        图4: 各维度的预测性能柱状图
        
        参数:
        -----------
        correlations : np.ndarray
            Pearson相关系数 (n_dimensions,)
        rmse_values : np.ndarray
            RMSE值 (n_dimensions,)
        dimension_names : list
            维度名称
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
        
        x = np.arange(len(dimension_names))
        width = 0.6
        
        # 子图1: 相关系数
        colors = ['green' if c > 0.5 else 'orange' if c > 0.3 else 'red' 
                 for c in correlations]
        bars1 = ax1.bar(x, correlations, width, color=colors, alpha=0.7,
                       edgecolor='black', linewidth=1)
        ax1.axhline(y=0.5, color='darkgreen', linestyle='--', 
                   linewidth=2, label='Good threshold (r>0.5)')
        ax1.set_ylabel('Pearson Correlation (r)', fontweight='bold')
        ax1.set_title('Model Performance by Perceptual Dimension', 
                     fontweight='bold', fontsize=13)
        ax1.set_xticks(x)
        ax1.set_xticklabels(dimension_names, rotation=45, ha='right')
        ax1.set_ylim([0, 1])
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
        
        # 子图2: RMSE
        bars2 = ax2.bar(x, rmse_values, width, color='steelblue', alpha=0.7,
                       edgecolor='black', linewidth=1)
        ax2.axhline(y=15, color='red', linestyle='--', 
                   linewidth=2, label='Target RMSE (<15)')
        ax2.set_ylabel('RMSE (0-100 scale)', fontweight='bold')
        ax2.set_xlabel('Perceptual Dimensions', fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(dimension_names, rotation=45, ha='right')
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3, linestyle='--')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, format='pdf')
        logger.info(f"已保存: {save_name}")
        plt.close()
    
    def plot_feature_distribution(
        self,
        features: np.ndarray,
        feature_names: List[str],
        save_name: str = 'feature_distributions.pdf'
    ):
        """
        图5: 音频特征分布（小提琴图）
        
        参数:
        -----------
        features : np.ndarray
            特征矩阵 (n_samples, n_features)
        feature_names : list
            特征名称
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # 数据标准化用于可视化
        features_normalized = (features - features.mean(axis=0)) / features.std(axis=0)
        
        positions = np.arange(1, len(feature_names) + 1)
        parts = ax.violinplot(features_normalized, positions=positions, 
                             showmeans=True, showmedians=True)
        
        # 美化小提琴图
        for pc in parts['bodies']:
            pc.set_facecolor('lightblue')
            pc.set_alpha(0.7)
            pc.set_edgecolor('black')
            pc.set_linewidth(1)
        
        ax.set_xticks(positions)
        ax.set_xticklabels(feature_names, rotation=45, ha='right')
        ax.set_ylabel('Normalized Feature Value', fontweight='bold')
        ax.set_title('Distribution of Audio Features (Standardized)', 
                    fontweight='bold')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, format='pdf')
        logger.info(f"已保存: {save_name}")
        plt.close()
    
    def plot_loocv_convergence(
        self,
        train_losses: List[np.ndarray],
        dimension_names: List[str],
        save_name: str = 'loocv_convergence.pdf'
    ):
        """
        图6: LOOCV训练收敛曲线
        
        参数:
        -----------
        train_losses : list of np.ndarray
            每个fold的训练损失
        dimension_names : list
            维度名称
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # 绘制前6个维度的收敛曲线
        for i in range(min(6, len(train_losses))):
            if len(train_losses[i]) > 0:
                ax.plot(train_losses[i], alpha=0.7, linewidth=2,
                       label=dimension_names[i])
        
        ax.set_xlabel('Training Epoch', fontweight='bold')
        ax.set_ylabel('MSE Loss', fontweight='bold')
        ax.set_title('LOOCV Training Convergence', fontweight='bold')
        ax.set_yscale('log')
        ax.legend(loc='upper right', ncol=2)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, format='pdf')
        logger.info(f"已保存: {save_name}")
        plt.close()
    
    def create_summary_figure(
        self,
        bt_scores: Dict[str, np.ndarray],
        features: np.ndarray,
        predictions: np.ndarray,
        actuals: np.ndarray,
        correlations: np.ndarray,
        feature_names: List[str],
        dimension_names: List[str],
        save_name: str = 'summary_results.pdf'
    ):
        """
        图7: 综合结果概览（多子图）
        
        这是一个4x2的综合图，适合作为论文的主要结果图。
        """
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 子图A: BT分数对比（箱型图）
        ax1 = fig.add_subplot(gs[0, 0])
        dim_name = dimension_names[4]  # Localization Precision
        if dim_name in bt_scores:
            # 提取分值
            scores_dict = bt_scores[dim_name]
            if isinstance(scores_dict, dict) and 'beta_scores' in scores_dict:
                scores = scores_dict['beta_scores']
            else:
                scores = scores_dict
            n_samples = len(scores)
            data = [scores[:n_samples//2], scores[n_samples//2:]]
            ax1.boxplot(data, labels=['Binaural', 'Stereo'],
                       patch_artist=True,
                       boxprops=dict(facecolor='lightblue', alpha=0.7))
            ax1.set_ylabel('BT Score')
            ax1.set_title('(A) Localization Precision', fontweight='bold')
            ax1.grid(axis='y', alpha=0.3)
        
        # 子图B: 特征相关性（缩略热图）
        ax2 = fig.add_subplot(gs[0, 1])
        corr_matrix = np.corrcoef(features.T)
        im = ax2.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
        ax2.set_xticks(range(len(feature_names)))
        ax2.set_yticks(range(len(feature_names)))
        ax2.set_xticklabels(feature_names, rotation=45, ha='right', fontsize=8)
        ax2.set_yticklabels(feature_names, fontsize=8)
        ax2.set_title('(B) Feature Correlation', fontweight='bold')
        plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
        
        # 子图C: 预测准确性（典型维度）
        ax3 = fig.add_subplot(gs[0, 2])
        dim_idx = 4  # Localization Precision
        y_pred = predictions[:, dim_idx]
        y_true = actuals[:, dim_idx]
        ax3.scatter(y_true, y_pred, alpha=0.6, s=40)
        min_val, max_val = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
        ax3.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        corr = np.corrcoef(y_true, y_pred)[0, 1]
        ax3.text(0.05, 0.95, f'r = {corr:.3f}', transform=ax3.transAxes,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax3.set_xlabel('Actual BT Score')
        ax3.set_ylabel('Predicted Score')
        ax3.set_title('(C) Prediction Accuracy', fontweight='bold')
        ax3.grid(alpha=0.3)
        
        # 子图D-F: 不同维度的性能柱状图（相关系数）
        ax4 = fig.add_subplot(gs[1, :])
        x = np.arange(len(dimension_names))
        colors = ['green' if c > 0.5 else 'orange' if c > 0.3 else 'red' 
                 for c in correlations]
        ax4.bar(x, correlations, color=colors, alpha=0.7, edgecolor='black')
        ax4.axhline(y=0.5, color='darkgreen', linestyle='--', linewidth=2)
        ax4.set_xticks(x)
        ax4.set_xticklabels(dimension_names, rotation=45, ha='right')
        ax4.set_ylabel('Pearson r')
        ax4.set_ylim([0, 1])
        ax4.set_title('(D) Model Performance Across Dimensions', fontweight='bold')
        ax4.grid(axis='y', alpha=0.3)
        
        # 子图G: 特征分布
        ax5 = fig.add_subplot(gs[2, :2])
        features_norm = (features - features.mean(axis=0)) / features.std(axis=0)
        positions = np.arange(1, len(feature_names) + 1)
        parts = ax5.violinplot(features_norm, positions=positions, showmeans=True)
        for pc in parts['bodies']:
            pc.set_facecolor('lightblue')
            pc.set_alpha(0.7)
        ax5.set_xticks(positions)
        ax5.set_xticklabels(feature_names, rotation=45, ha='right')
        ax5.set_ylabel('Normalized Value')
        ax5.set_title('(E) Feature Distributions', fontweight='bold')
        ax5.grid(axis='y', alpha=0.3)
        ax5.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
        
        # 子图H: 维度类别性能对比
        ax6 = fig.add_subplot(gs[2, 2])
        # 按类别分组：音质(0-3), 定位(4-7), 空间感(8-11)
        categories = ['Timbre\n(0-3)', 'Localization\n(4-7)', 'Spatial\n(8-11)']
        cat_corrs = [
            correlations[0:4].mean(),
            correlations[4:8].mean(),
            correlations[8:12].mean()
        ]
        colors_cat = ['#FF6B6B', '#4ECDC4', '#95E1D3']
        bars = ax6.bar(categories, cat_corrs, color=colors_cat, alpha=0.8, 
                      edgecolor='black', linewidth=2)
        ax6.set_ylabel('Mean Pearson r')
        ax6.set_ylim([0, 1])
        ax6.set_title('(F) Performance by Category', fontweight='bold')
        ax6.grid(axis='y', alpha=0.3)
        
        # 为每个柱子添加数值标签
        for bar, val in zip(bars, cat_corrs):
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.savefig(self.output_dir / save_name, format='pdf')
        logger.info(f"已保存综合图: {save_name}")
        plt.close()
    
    def generate_all_figures(
        self,
        system_results: Dict
    ):
        """
        一次性生成所有AES论文图表。
        
        参数:
        -----------
        system_results : dict
            包含所有系统结果的字典:
            - bt_scores: BT分值
            - features: 音频特征
            - predictions: MLP预测
            - actuals: 实际BT分值
            - correlations: 相关系数
            - rmse_values: RMSE值
            - feature_names: 特征名称
            - dimension_names: 维度名称
        """
        logger.info("\n" + "="*70)
        logger.info("生成 AES 论文图表")
        logger.info("="*70)
        
        # 提取数据
        bt_scores = system_results.get('bt_scores', {})
        features = system_results.get('features')
        predictions = system_results.get('predictions')
        actuals = system_results.get('actuals')
        correlations = system_results.get('correlations')
        rmse_values = system_results.get('rmse_values')
        feature_names = system_results.get('feature_names', [])
        dimension_names = system_results.get('dimension_names', [])
        
        # 生成各个图表
        if bt_scores:
            self.plot_bt_scores_comparison(bt_scores)
        
        if features is not None and feature_names:
            self.plot_feature_correlation_matrix(features, feature_names)
            self.plot_feature_distribution(features, feature_names)
        
        if predictions is not None and actuals is not None and dimension_names:
            # 精简要求：优先生成 4x3 的 11 子图散点图
            self.plot_prediction_grid(predictions, actuals, dimension_names)
            # 兼容保留：代表性维度精细散点图
            self.plot_prediction_vs_actual(predictions, actuals, dimension_names)
        
        if correlations is not None and rmse_values is not None and dimension_names:
            self.plot_dimension_performance_bar(correlations, rmse_values, dimension_names)
        
        # 生成综合图
        if all(x is not None for x in [bt_scores, features, predictions, actuals, 
                                        correlations, feature_names, dimension_names]):
            self.create_summary_figure(
                bt_scores, features, predictions, actuals,
                correlations, feature_names, dimension_names
            )
        
        logger.info(f"所有图表已保存到 {self.output_dir}")
        logger.info("="*70)
    
    def plot_3d_perceptual_space(
        self,
        predictions: np.ndarray,
        dimension_names: List[str],
        sample_labels: Optional[List[str]] = None,
        method: str = 'pca',
        save_name: str = '3d_perceptual_space.pdf'
    ) -> None:
        """
        绘制 3D 感知空间映射，将 11 维感知空间降维到 3D。
        
        参数:
        -----------
        predictions : np.ndarray
            形状 (n_samples, 11) 的预测感知维度
        dimension_names : list
            维度名称
        sample_labels : list, optional
            样本标签用于着色
        method : str
            降维方法: 'pca' 或 'tsne'
        save_name : str
            保存文件名
        """
        if predictions.shape[0] < 3:
            logger.warning("样本数过少，无法进行 3D 降维")
            return
        
        if predictions.shape[1] < 3:
            logger.warning("维度数过少，无法进行 3D 降维")
            return
        
        # 数据标准化
        predictions_normalized = (predictions - predictions.mean(axis=0)) / (predictions.std(axis=0) + 1e-6)
        
        # 降维到 3D
        if method.lower() == 'pca':
            reducer = PCA(n_components=3)
            points_3d = reducer.fit_transform(predictions_normalized)
            explained_var = reducer.explained_variance_ratio_
            title_suffix = f"PCA (解释方差: {explained_var.sum():.1%})"
        elif method.lower() == 'tsne':
            reducer = TSNE(n_components=3, random_state=42, perplexity=min(30, predictions.shape[0]-1))
            points_3d = reducer.fit_transform(predictions_normalized)
            title_suffix = "t-SNE"
        else:
            logger.error(f"未知的降维方法: {method}")
            return
        
        # 创建 3D 散点图
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # 获取颜色映射
        if sample_labels is not None:
            unique_labels = list(set(sample_labels))
            colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
            color_map = {label: colors[i] for i, label in enumerate(unique_labels)}
            point_colors = [color_map[label] for label in sample_labels]
            
            # 按标签分组绘制
            for label, color in color_map.items():
                mask = np.array(sample_labels) == label
                ax.scatter(points_3d[mask, 0], points_3d[mask, 1], points_3d[mask, 2],
                          c=[color], label=label, s=100, alpha=0.7, edgecolors='black', linewidth=1)
        else:
            ax.scatter(points_3d[:, 0], points_3d[:, 1], points_3d[:, 2],
                      c=np.arange(predictions.shape[0]), cmap='viridis', s=100, alpha=0.7,
                      edgecolors='black', linewidth=1)
        
        # 设置标签和标题
        ax.set_xlabel(f'维度 1', fontsize=11)
        ax.set_ylabel(f'维度 2', fontsize=11)
        ax.set_zlabel(f'维度 3', fontsize=11)
        ax.set_title(f'感知空间 3D 映射 ({title_suffix})', fontsize=12, fontweight='bold')
        
        if sample_labels is not None:
            ax.legend(loc='upper right', fontsize=10)
        
        # 旋转视角以获得最佳观看效果
        ax.view_init(elev=20, azim=45)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, format='pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"已保存 3D 感知空间图: {save_name}")
    
    def plot_3d_correlation_heatmap(
        self,
        predictions: np.ndarray,
        dimension_names: List[str],
        save_name: str = '3d_correlations.pdf'
    ) -> None:
        """
        绘制感知维度之间的 3D 相关性热力图（使用 3 个主要维度）。
        
        参数:
        -----------
        predictions : np.ndarray
            形状 (n_samples, 11) 的预测感知维度
        dimension_names : list
            维度名称
        save_name : str
            保存文件名
        """
        # PCA 获取前 3 个主成分
        pca = PCA(n_components=min(3, predictions.shape[1]))
        predictions_pca = pca.fit_transform(predictions)
        
        # 创建 3D 散点图，每个维度代表一个方向
        fig = plt.figure(figsize=(12, 5))
        
        # 子图 1: 前 3 个主成分的 3D 散点图
        ax1 = fig.add_subplot(121, projection='3d')
        scatter = ax1.scatter(predictions_pca[:, 0], predictions_pca[:, 1], predictions_pca[:, 2],
                            c=np.arange(predictions.shape[0]), cmap='viridis', s=100, alpha=0.7,
                            edgecolors='black', linewidth=1)
        ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontsize=10)
        ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontsize=10)
        if predictions_pca.shape[1] > 2:
            ax1.set_zlabel(f'PC3 ({pca.explained_variance_ratio_[2]:.1%})', fontsize=10)
        ax1.set_title('前 3 个主成分', fontsize=11, fontweight='bold')
        ax1.view_init(elev=20, azim=45)
        
        # 子图 2: 相关系数矩阵热力图（针对所有 11 个维度）
        ax2 = fig.add_subplot(122)
        corr_matrix = np.corrcoef(predictions.T)
        im = ax2.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
        
        # 设置刻度标签
        tick_positions = np.arange(len(dimension_names))
        ax2.set_xticks(tick_positions)
        ax2.set_yticks(tick_positions)
        ax2.set_xticklabels([name[:8] for name in dimension_names], rotation=45, fontsize=8)
        ax2.set_yticklabels([name[:8] for name in dimension_names], fontsize=8)
        ax2.set_title('感知维度相关系数', fontsize=11, fontweight='bold')
        
        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax2, label='相关系数')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, format='pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"已保存 3D 相关性热力图: {save_name}")
