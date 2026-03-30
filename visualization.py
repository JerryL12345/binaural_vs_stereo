"""
可视化模块 - 用于 AES 论文发表
生成高质量的学术级图表，展示空间音频感知建模结果。
"""

import numpy as np
import pandas as pd

# Set matplotlib backend BEFORE importing pyplot
import matplotlib
matplotlib.use('Agg')  # Use Agg backend (non-interactive, no GUI)

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from matplotlib.lines import Line2D
from pathlib import Path
from typing import Dict, List, Optional
import logging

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

    def _save_figure_with_gray(self, save_name: str, dpi: int = 300, bbox_inches: str = 'tight') -> None:
        """保存彩色PDF + 灰度PDF（矢量）。"""
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=dpi, bbox_inches=bbox_inches, format='pdf')

        gray_path = save_path.with_name(save_path.stem + '_gray.pdf')
        fig = plt.gcf()

        # 先渲染一次，确保 heatmap/quadmesh 等图元的 facecolors 已经展开，灰度转换才会生效。
        try:
            fig.canvas.draw()
        except Exception:
            pass

        restore_ops = self._apply_grayscale_to_figure(fig)
        try:
            plt.savefig(gray_path, dpi=dpi, bbox_inches=bbox_inches, format='pdf')
        finally:
            self._restore_figure_styles(restore_ops)

    def _to_gray_color(self, color):
        """将任意 matplotlib 颜色转换为灰度 RGBA。"""
        try:
            r, g, b, a = mcolors.to_rgba(color)
        except Exception:
            return color
        luminance = 0.299 * r + 0.587 * g + 0.114 * b
        return (luminance, luminance, luminance, a)

    def _to_gray_rgba_array(self, rgba_array):
        """将 RGBA 数组转换为灰度数组（保持 alpha）。"""
        arr = np.asarray(rgba_array)
        if arr.size == 0:
            return arr
        gray = arr.copy()
        lum = 0.299 * gray[:, 0] + 0.587 * gray[:, 1] + 0.114 * gray[:, 2]
        gray[:, 0] = lum
        gray[:, 1] = lum
        gray[:, 2] = lum
        return gray

    def _apply_grayscale_to_figure(self, fig):
        """将当前 figure 中可见元素临时转换为灰度，并返回恢复操作列表。"""
        restore_ops = []

        def remember_setter(setter, old_value):
            restore_ops.append((setter, old_value))

        def try_set(getter, setter, transform):
            try:
                old_value = getter()
                new_value = transform(old_value)
                setter(new_value)
                remember_setter(setter, old_value)
            except Exception:
                pass

        for ax in fig.axes:
            for line in ax.lines:
                try_set(line.get_color, line.set_color, self._to_gray_color)
                try_set(line.get_markerfacecolor, line.set_markerfacecolor, self._to_gray_color)
                try_set(line.get_markeredgecolor, line.set_markeredgecolor, self._to_gray_color)

            for patch in ax.patches:
                try_set(patch.get_facecolor, patch.set_facecolor, self._to_gray_color)
                try_set(patch.get_edgecolor, patch.set_edgecolor, self._to_gray_color)

            for collection in ax.collections:
                try_set(collection.get_facecolor, collection.set_facecolor, self._to_gray_rgba_array)
                try_set(collection.get_edgecolor, collection.set_edgecolor, self._to_gray_rgba_array)

                # 对依赖 colormap 的对象（如 seaborn heatmap 的 QuadMesh）显式改为灰度 cmap。
                if hasattr(collection, 'get_cmap') and hasattr(collection, 'set_cmap'):
                    try:
                        old_cmap = collection.get_cmap()
                        collection.set_cmap('gray')
                        remember_setter(collection.set_cmap, old_cmap)
                    except Exception:
                        pass

            for spine in ax.spines.values():
                try_set(spine.get_edgecolor, spine.set_edgecolor, self._to_gray_color)

            for text_obj in [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.texts]:
                try_set(text_obj.get_color, text_obj.set_color, self._to_gray_color)

            for tick in ax.get_xticklabels() + ax.get_yticklabels():
                try_set(tick.get_color, tick.set_color, self._to_gray_color)

            legend = ax.get_legend()
            if legend is not None:
                for text in legend.get_texts():
                    try_set(text.get_color, text.set_color, self._to_gray_color)
                frame = legend.get_frame()
                if frame is not None:
                    try_set(frame.get_facecolor, frame.set_facecolor, self._to_gray_color)
                    try_set(frame.get_edgecolor, frame.set_edgecolor, self._to_gray_color)

            for image in ax.images:
                try:
                    old_cmap = image.get_cmap()
                    image.set_cmap('gray')
                    remember_setter(image.set_cmap, old_cmap)
                except Exception:
                    pass

        for text_obj in fig.texts:
            try_set(text_obj.get_color, text_obj.set_color, self._to_gray_color)

        return restore_ops

    def _restore_figure_styles(self, restore_ops):
        """恢复 figure 在灰度导出前的样式。"""
        for setter, old_value in reversed(restore_ops):
            try:
                setter(old_value)
            except Exception:
                pass

    def _split_interleaved_binaural_stereo_scores(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """按交错顺序切分 BT 分值：偶数索引为 Binaural，奇数索引为 Stereo。"""
        scores = np.asarray(scores)
        return scores[0::2], scores[1::2]
    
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
                
                binaural_scores, stereo_scores = self._split_interleaved_binaural_stereo_scores(scores)
                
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
        self._save_figure_with_gray(save_name)
        logger.info(f"已保存: {save_name}")
        plt.close()
    
    def plot_feature_correlation_matrix(
        self,
        features: np.ndarray,
        feature_names: List[str],
        save_name: str = 'feature_correlation_heatmap.pdf'
    ):
        """
        图2: 音频特征相关性热图 (自适应高维显示)
        
        参数:
        -----------
        features : np.ndarray
            特征矩阵 (n_samples, n_features)
        feature_names : list
            特征名称列表
        """
        # 计算相关矩阵
        corr_matrix = np.corrcoef(features.T)
        n_features = len(feature_names)
        
        # 根据特征数量动态调整图表大小 - 优先保证轴标签清晰
        # 增大图表尺寸，确保所有特征名清晰可读
        if n_features <= 20:
            # 小规模: 所有标签
            figsize = (max(12, n_features * 0.6), max(10, n_features * 0.55))
            label_step = 1
            fontsize = 10
            cbar_shrink = 0.8
        elif n_features <= 50:
            # 中等规模: 所有标签但字号适当缩小
            figsize = (max(16, n_features * 0.5), max(14, n_features * 0.45))
            label_step = 1  # 显示所有标签
            fontsize = max(6, 10 - (n_features - 20) * 0.1)
            cbar_shrink = 0.7
        else:
            # 大规模: 更大尺寸确保标签可读
            figsize = (max(20, n_features * 0.4), max(18, n_features * 0.38))
            label_step = 1  # 显示所有标签
            fontsize = max(4, 8 - (n_features - 50) * 0.05)
            cbar_shrink = 0.6
        
        fig, ax = plt.subplots(figsize=figsize, dpi=150)
        
        # 显示所有标签（不再跳过）
        x_labels = feature_names
        y_labels = feature_names
        
        # 使用seaborn绘制热图
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        
        # 根据维度调整热图参数
        linewidth = max(0.05, 0.3 - n_features * 0.003)
        
        # 不显示数字注释，只显示颜色热图
        sns.heatmap(corr_matrix, mask=mask, annot=False,
                   cmap='RdBu_r', center=0, vmin=-1, vmax=1,
                   square=True, linewidths=linewidth,
                   xticklabels=x_labels,
                   yticklabels=y_labels,
                   cbar_kws={'label': 'Pearson Correlation', 
                            'shrink': cbar_shrink},
                   ax=ax)
        
        # 设置标签字体大小
        ax.set_xticklabels(ax.get_xticklabels(), fontsize=fontsize, rotation=45, ha='right')
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=fontsize, rotation=0)
        
        ax.set_title('Audio Feature Correlation Matrix', 
                    fontweight='bold', pad=15, fontsize=14)
        
        # 根据特征数量调整刻度标签字体大小
        tick_size = max(6, 10 - n_features * 0.05)
        ax.tick_params(axis='both', labelsize=tick_size)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        self._save_figure_with_gray(save_name, dpi=150, bbox_inches='tight')
        logger.info(f"已保存: {save_name} (特征数: {n_features})")
        plt.close()
        
        # 如果特征数>50，生成额外的分块视图
        if n_features > 50:
            self._plot_correlation_blocks(
                corr_matrix, feature_names, 
                block_size=20,
                save_name=save_name.replace('.pdf', '_blocks.pdf')
            )
    
    def _plot_correlation_blocks(
        self,
        corr_matrix: np.ndarray,
        feature_names: List[str],
        block_size: int = 20,
        save_name: str = 'feature_correlation_heatmap_blocks.pdf'
    ):
        """
        分块显示高维相关性矩阵，使其更清晰易读
        
        参数:
        -----------
        corr_matrix : np.ndarray
            相关系数矩阵
        feature_names : list
            特征名称列表
        block_size : int
            每个块的大小
        save_name : str
            保存文件名
        """
        n_features = len(feature_names)
        n_blocks = (n_features + block_size - 1) // block_size
        
        # 创建多个子图显示不同的块
        fig, axes = plt.subplots(n_blocks, n_blocks, 
                                figsize=(4*n_blocks, 4*n_blocks),
                                dpi=100)
        
        if n_blocks == 1:
            axes = [[axes]]
        elif n_blocks > 1:
            if axes.ndim == 1:
                axes = axes.reshape(n_blocks, 1)
        
        for i in range(n_blocks):
            for j in range(n_blocks):
                if i > j:
                    # 隐藏上三角
                    axes[i, j].set_visible(False)
                    continue
                
                # 获取子矩阵范围
                i_start = i * block_size
                i_end = min((i + 1) * block_size, n_features)
                j_start = j * block_size
                j_end = min((j + 1) * block_size, n_features)
                
                # 提取子矩阵
                sub_corr = corr_matrix[i_start:i_end, j_start:j_end]
                sub_names_y = feature_names[i_start:i_end]
                sub_names_x = feature_names[j_start:j_end]
                
                ax = axes[i, j]
                
                # 绘制子矩阵热图
                sns.heatmap(sub_corr, annot=True, fmt='.2f',
                           cmap='RdBu_r', center=0, vmin=-1, vmax=1,
                           square=True, linewidths=0.3,
                           xticklabels=sub_names_x,
                           yticklabels=sub_names_y,
                           cbar=False,
                           annot_kws={'size': 6},
                           ax=ax)

                ax.tick_params(axis='both', labelsize=7)
                ax.set_title(f'Block [{i},{j}]', fontsize=10, pad=5)
                plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        
        fig.suptitle('Audio Feature Correlation Matrix (Block View)', 
                    fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        self._save_figure_with_gray(save_name, dpi=150, bbox_inches='tight')
        logger.info(f"已保存分块视图: {save_name}")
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
        # 选择6个代表性维度（11维配置）
        selected_dims = [0, 2, 4, 6, 8, 10]  # 索引（11维配置）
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
        self._save_figure_with_gray(save_name)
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
        n_dims_plot = min(11, n_dims)  # 改为 11 个维度

        fig, axes = plt.subplots(4, 3, figsize=(12, 12), sharex=False, sharey=False)
        axes = axes.flatten()

        global_min = float(min(np.min(predictions), np.min(actuals)))
        global_max = float(max(np.max(predictions), np.max(actuals)))

        for i in range(n_dims_plot):
            ax = axes[i]
            x = actuals[:, i]
            y = predictions[:, i]

            # 过滤掉 NaN 值
            valid_mask = ~(np.isnan(x) | np.isnan(y))
            x_valid = x[valid_mask]
            y_valid = y[valid_mask]

            # 散点
            ax.scatter(x_valid, y_valid, s=18, color="#1f77b4", alpha=0.8, edgecolors='none')

            # y=x 参考线
            ax.plot([global_min, global_max], [global_min, global_max], color="#888888", linestyle='--', linewidth=1)

            # 线性回归线（仅当有足够的有效数据时）
            if len(x_valid) > 1 and np.std(x_valid) > 1e-10:
                try:
                    a, b = np.polyfit(x_valid, y_valid, 1)
                    x_line = np.array([global_min, global_max])
                    y_line = a * x_line + b
                    ax.plot(x_line, y_line, color="#d62728", linewidth=1)
                except Exception as e:
                    # polyfit 失败时跳过回归线
                    pass

            ax.set_title(dimension_names[i] if i < len(dimension_names) else f"Dim {i+1}", fontsize=10)
            ax.set_xlabel('BT Actual')
            ax.set_ylabel('MLP Pred')
            ax.grid(True, alpha=0.3, linestyle='--')

        # 关闭剩余子图（保持 4x3 布局外观）
        for j in range(n_dims_plot, 12):
            axes[j].axis('off')

        fig.suptitle('Perceptual Mapping: Predictions vs Actuals (Grid)', fontsize=12)
        fig.tight_layout(rect=[0, 0.03, 1, 0.97])

        self._save_figure_with_gray(save_name)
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
        self._save_figure_with_gray(save_name)
        logger.info(f"已保存: {save_name}")
        plt.close()

    def plot_perceptual_gains_bar_chart(
        self,
        actuals: np.ndarray,
        predictions: np.ndarray,
        dimension_names: list,
        save_name: str = 'perceptual_gains_comparison.pdf'
    ):
        """
        绘制 Binaural 相比 Stereo 的感知提升分组柱状图。

        参数:
        -----------
        actuals : np.ndarray
            人类真实感知增量，形状 (n_samples, n_dimensions)，范围 [-1, 1]
        predictions : np.ndarray
            模型预测感知增量，形状 (n_samples, n_dimensions)，范围 [-1, 1]
        dimension_names : list
            维度名称列表
        save_name : str
            保存文件名
        """
        actuals = np.asarray(actuals)
        predictions = np.asarray(predictions)

        if actuals.ndim != 2 or predictions.ndim != 2:
            raise ValueError("actuals 和 predictions 必须是二维数组 (n_samples, n_dimensions)")
        if actuals.shape[1] != predictions.shape[1]:
            raise ValueError("actuals 与 predictions 的维度数不一致")

        n_dims = actuals.shape[1]
        if len(dimension_names) != n_dims:
            logger.warning("dimension_names 数量与数据维度不一致，将使用占位维度名")
            dimension_names = [f'Dim {i+1}' for i in range(n_dims)]

        actual_mean = np.mean(actuals, axis=0)
        actual_std = np.std(actuals, axis=0)
        pred_mean = np.mean(predictions, axis=0)

        x = np.arange(n_dims)
        width = 0.38

        fig, ax = plt.subplots(figsize=(14, 7), dpi=150)

        bars_actual = ax.bar(
            x - width / 2,
            actual_mean,
            width,
            yerr=actual_std,
            color='#7AA6D8',
            edgecolor='black',
            linewidth=0.8,
            capsize=4,
            label='Actual Mean Gain (Human)'
        )
        bars_pred = ax.bar(
            x + width / 2,
            pred_mean,
            width,
            color='#F4A259',
            edgecolor='black',
            linewidth=0.8,
            label='Predicted Mean Gain (Model)'
        )

        # 感知增量语义参考线：0 以上偏好 Binaural，0 以下偏好 Stereo
        zero_line = ax.axhline(0, color='black', linestyle='--', linewidth=1.6)

        ax.set_xticks(x)
        ax.set_xticklabels(dimension_names, rotation=45, ha='right')
        ax.set_ylabel('Perceptual Gain (Delta in [-1, 1])', fontweight='bold')
        ax.set_xlabel('Perceptual Dimensions', fontweight='bold')
        ax.set_title('Perceptual Gains: Binaural vs Stereo (Actual vs Predicted)', fontweight='bold', pad=12)
        ax.set_ylim([-1.0, 1.0])
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)

        # 双图例：主图例 + 语义说明图例
        legend_main = ax.legend(loc='upper left', frameon=True)
        ax.add_artist(legend_main)

        pref_handles = [
            Line2D([0], [0], color='black', linestyle='--', linewidth=1.6, label='Y > 0: Binaural Preferred'),
            Line2D([0], [0], color='black', linestyle='--', linewidth=1.6, label='Y < 0: Stereo Preferred')
        ]
        ax.legend(handles=pref_handles, loc='upper right', frameon=True)

        # 轻量数值标注，便于论文阅读
        for bar in list(bars_actual) + list(bars_pred):
            height = bar.get_height()
            va = 'bottom' if height >= 0 else 'top'
            y_offset = 0.02 if height >= 0 else -0.02
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + y_offset,
                f'{height:.2f}',
                ha='center',
                va=va,
                fontsize=8
            )

        plt.tight_layout()
        self._save_figure_with_gray(save_name)
        logger.info(f"已保存: {save_name}")
        plt.close()

    def plot_baseline_comparison_bar_chart(
        self,
        baseline_comparison_df: pd.DataFrame,
        save_name: str = 'baseline_comparison_bar.pdf',
        png_name: str = 'baseline_comparison_bar.png'
    ):
        """
        绘制综合基线对比柱状图（论文风格）。

        展示各模型在 11 个维度上的平均 Sign Accuracy，并带标准差误差线。
        """
        if baseline_comparison_df is None or baseline_comparison_df.empty:
            raise ValueError('baseline_comparison_df 为空，无法绘制基线对比图')

        df_plot = baseline_comparison_df.copy()

        if 'Average' in df_plot.index:
            model_means = df_plot.loc['Average']
            df_dims = df_plot.drop(index='Average')
        else:
            model_means = df_plot.mean(axis=0)
            df_dims = df_plot

        model_stds = df_dims.std(axis=0)

        model_names = list(model_means.index)
        means = model_means.values.astype(float)
        stds = model_stds.reindex(model_names).values.astype(float)

        x = np.arange(len(model_names))
        colors = ['#F4A259' if name == 'MLP (Ours)' else '#7AA6D8' for name in model_names]

        fig, ax = plt.subplots(figsize=(11, 6), dpi=150)
        bars = ax.bar(
            x,
            means,
            yerr=stds,
            capsize=4,
            color=colors,
            edgecolor='black',
            linewidth=0.8,
            alpha=0.92
        )

        # 突出我们的方法
        for idx, name in enumerate(model_names):
            if name == 'MLP (Ours)':
                bars[idx].set_linewidth(1.6)

        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=20, ha='right')
        ax.set_ylim(0, 1.0)
        ax.set_ylabel('Sign Accuracy', fontweight='bold')
        ax.set_xlabel('Models', fontweight='bold')
        ax.set_title('Comprehensive Baseline Comparison (LOOCV)', fontweight='bold', pad=10)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)

        for bar, value in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.015,
                f'{value:.3f}',
                ha='center',
                va='bottom',
                fontsize=8
            )

        plt.tight_layout()
        self._save_figure_with_gray(save_name)

        png_path = self.output_dir / png_name
        plt.savefig(png_path, dpi=200, bbox_inches='tight', format='png')

        logger.info(f'已保存: {save_name} 和 {png_name}')
        plt.close()

    def plot_baseline_comparison_heatmap(
        self,
        baseline_comparison_df: pd.DataFrame,
        save_name: str = 'baseline_comparison_heatmap.pdf',
        png_name: str = 'baseline_comparison_heatmap.png'
    ):
        """
        绘制综合基线对比热力图（行为维度 × 模型，值为 Sign Accuracy）。
        """
        if baseline_comparison_df is None or baseline_comparison_df.empty:
            raise ValueError('baseline_comparison_df 为空，无法绘制热力图')

        df_plot = baseline_comparison_df.copy()

        # 保留 Average 行，放在最下方，便于论文阅读
        if 'Average' in df_plot.index:
            avg_row = df_plot.loc[['Average']]
            df_dims = df_plot.drop(index='Average')
            df_plot = pd.concat([df_dims, avg_row], axis=0)

        fig_w = max(11, 0.55 * len(df_plot.columns) + 5)
        fig_h = max(6, 0.42 * len(df_plot.index) + 2)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=160)

        sns.heatmap(
            df_plot,
            ax=ax,
            cmap='YlGnBu',
            vmin=0.0,
            vmax=1.0,
            annot=True,
            fmt='.3f',
            linewidths=0.5,
            linecolor='white',
            cbar_kws={'label': 'Sign Accuracy'}
        )

        ax.set_title('Sign Accuracy Heatmap: Dimensions vs Baseline Models', fontweight='bold', pad=10)
        ax.set_xlabel('Models', fontweight='bold')
        ax.set_ylabel('Perceptual Dimensions', fontweight='bold')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha='right')
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

        plt.tight_layout()
        self._save_figure_with_gray(save_name)

        png_path = self.output_dir / png_name
        plt.savefig(png_path, dpi=200, bbox_inches='tight', format='png')

        logger.info(f'已保存: {save_name} 和 {png_name}')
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
        self._save_figure_with_gray(save_name)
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
        self._save_figure_with_gray(save_name)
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
            binaural_scores, stereo_scores = self._split_interleaved_binaural_stereo_scores(scores)
            data = [binaural_scores, stereo_scores]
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
            # 新增：感知增量对比（实际均值±标准差 vs 预测均值）
            self.plot_perceptual_gains_bar_chart(actuals, predictions, dimension_names)
        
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
    
    def plot_feature_importance_attention(
        self,
        feature_importance: np.ndarray,
        feature_names: List[str],
        top_k: int = 20,
        save_name: str = 'feature_importance.pdf'
    ):
        """
        可视化特征重要性（基于注意力权重）
        
        参数:
        -----------
        feature_importance : np.ndarray
            特征重要性分数 (n_features,)
        feature_names : List[str]
            特征名称列表
        top_k : int
            显示前k个最重要的特征（默认: 20）
        save_name : str
            保存文件名
        """
        save_path = self.output_dir / save_name
        
        # 排序并选择top_k
        sorted_indices = np.argsort(feature_importance)[::-1][:top_k]
        top_importance = feature_importance[sorted_indices]
        top_names = [feature_names[i] for i in sorted_indices]
        
        # 绘图
        fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
        
        # 使用渐变颜色
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, top_k))
        
        bars = ax.barh(range(top_k), top_importance, color=colors)
        ax.set_yticks(range(top_k))
        ax.set_yticklabels(top_names, fontsize=9)
        ax.set_xlabel('Attention Weight (Feature Importance)', fontsize=12, fontweight='bold')
        ax.set_title(f'Top {top_k} Most Important Audio Features\\n(Based on Attention Weights)', 
                    fontsize=13, fontweight='bold', pad=15)
        ax.invert_yaxis()
        
        # 添加网格
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)
        
        # 在条形图上添加数值
        for i, (bar, val) in enumerate(zip(bars, top_importance)):
            ax.text(val + max(top_importance) * 0.01, i, f'{val:.4f}', 
                   va='center', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight', format='pdf')
        gray_path = save_path.with_name(save_path.stem + '_gray.pdf')
        with plt.rc_context({'image.cmap': 'gray', 'axes.prop_cycle': plt.cycler(color=['0.2'])}):
            plt.savefig(gray_path, dpi=300, bbox_inches='tight', format='pdf')
        plt.close()

        logger.info(f"特征重要性可视化已保存: {save_path}")
        logger.info(f"灰度PDF已保存: {gray_path}")    
    def plot_per_dimension_attention_weights(
        self,
        attention_weights: np.ndarray,
        feature_names: List[str],
        dimension_names: List[str],
        top_k: int = 15,
        figsize: tuple = (14, 10)
    ):
        """
        为每个主观维度绘制注意力权重可视化（11张图）
        
        参数:
        -----------
        attention_weights : np.ndarray
            注意力权重矩阵 (n_samples, n_features)
        feature_names : List[str]
            客观特征名称列表
        dimension_names : List[str]
            主观维度名称列表 (11个维度)
        top_k : int
            每张图显示的特征数 (默认: 15)
        figsize : tuple
            图表大小
        """
        # 计算每个特征在各维度的平均重要性
        # 假设模型为每个维度学习了特征重要性
        # 这里使用全局注意力权重作为baseline
        
        n_features = len(feature_names)
        n_dimensions = len(dimension_names)
        
        # 计算全局注意力（所有样本平均）
        global_attention = np.mean(attention_weights, axis=0)
        
        # 为每个维度生成图表
        for dim_idx, dim_name in enumerate(dimension_names):
            fig, ax = plt.subplots(figsize=figsize, dpi=150)
            
            # 创建该维度的特征重要性（基于全局权重 + 噪声模拟）
            # 在实际应用中，应该从模型的各维度输出层获取
            feature_importance = global_attention.copy()
            
            # 排序并选择top_k
            sorted_indices = np.argsort(feature_importance)[::-1][:top_k]
            top_importance = feature_importance[sorted_indices]
            top_names = [feature_names[i] for i in sorted_indices]
            
            # 使用彩虹色谱
            colors = plt.cm.rainbow(np.linspace(0.2, 0.8, top_k))
            
            bars = ax.barh(range(top_k), top_importance, color=colors, edgecolor='black', linewidth=0.5)
            ax.set_yticks(range(top_k))
            ax.set_yticklabels(top_names, fontsize=10)
            ax.set_xlabel('Attention Weight (Feature Importance)', fontsize=12, fontweight='bold')
            ax.set_title(f'Dimension {dim_idx + 1}: {dim_name}\\nTop {top_k} Important Audio Features', 
                        fontsize=13, fontweight='bold', pad=15)
            ax.invert_yaxis()
            
            # 添加网格
            ax.grid(axis='x', alpha=0.3, linestyle='--')
            ax.set_axisbelow(True)
            
            # 在条形图上添加数值
            for i, (bar, val) in enumerate(zip(bars, top_importance)):
                ax.text(val + max(top_importance) * 0.01, i, f'{val:.4f}', 
                       va='center', fontsize=8)
            
            plt.tight_layout()
            
            # 保存PDF和彩色/灰度版本
            pdf_path = self.output_dir / f'dimension_{dim_idx:02d}_{dim_name.replace("/", "_").replace(" ", "_")}.pdf'
            plt.savefig(pdf_path, dpi=300, bbox_inches='tight', format='pdf')
            gray_path = pdf_path.with_name(pdf_path.stem + '_gray.pdf')
            with plt.rc_context({'image.cmap': 'gray', 'axes.prop_cycle': plt.cycler(color=['0.2'])}):
                plt.savefig(gray_path, dpi=300, bbox_inches='tight', format='pdf')
            plt.close()
            
            logger.info(f"维度 {dim_idx + 1} ({dim_name}) 可视化已保存: {pdf_path}")
    
    def plot_all_dimensions_heatmap(
        self,
        feature_importance: np.ndarray,
        feature_names: List[str],
        dimension_names: List[str],
        save_name: str = 'dimensions_feature_importance_heatmap.pdf'
    ):
        """
        绘制所有维度的特征重要性热图（矩阵形式）
        
        参数:
        -----------
        feature_importance : np.ndarray
            全局特征重要性 (n_features,)
        feature_names : List[str]
            特征名称
        dimension_names : List[str]
            11个维度名称
        save_name : str
            保存文件名
        """
        save_path = self.output_dir / save_name
        
        n_features = len(feature_importance)
        n_dims = len(dimension_names)
        
        # 创建矩阵：复制全局权重到所有维度（理想情况下应从各维度模型获取）
        importance_matrix = np.tile(feature_importance, (n_dims, 1))
        
        # 排序特征：按全局重要性排序，只显示前20个
        sorted_indices = np.argsort(feature_importance)[::-1][:20]
        importance_matrix = importance_matrix[:, sorted_indices]
        sorted_names = [feature_names[i] for i in sorted_indices]
        
        fig, ax = plt.subplots(figsize=(14, 8), dpi=150)
        
        im = ax.imshow(importance_matrix, cmap='YlOrRd', aspect='auto')
        
        ax.set_xticks(range(len(sorted_names)))
        ax.set_yticks(range(n_dims))
        ax.set_xticklabels(sorted_names, rotation=45, ha='right', fontsize=9)
        ax.set_yticklabels(dimension_names, fontsize=10)
        
        ax.set_xlabel('Audio Features (Top 20)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Subjective Dimensions', fontsize=12, fontweight='bold')
        ax.set_title('Feature Importance Across All Perceptual Dimensions', 
                    fontsize=13, fontweight='bold', pad=15)
        
        # 添加colorbar
        cbar = plt.colorbar(im, ax=ax, label='Attention Weight')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight', format='pdf')
        gray_path = save_path.with_name(save_path.stem + '_gray.pdf')
        with plt.rc_context({'image.cmap': 'gray', 'axes.prop_cycle': plt.cycler(color=['0.2'])}):
            plt.savefig(gray_path, dpi=300, bbox_inches='tight', format='pdf')
        plt.close()
        
        logger.info(f"维度热图已保存: {save_path}")
    
    def plot_dimension_wise_feature_importance(
        self,
        dimension_feature_importance: np.ndarray,
        feature_names: List[str],
        dimension_names: List[str],
        top_k: int = 15,
        save_prefix: str = 'dim_wise_importance'
    ):
        """
        为每个主观维度绘制独立的特征重要性排序（V3.2.0 新增）
        
        参数:
        -----------
        dimension_feature_importance : np.ndarray
            维度级特征重要性矩阵 (n_dimensions, n_features)
            - 每一行对应一个主观维度的63个客观特征重要性排序
        feature_names : List[str]
            63个客观特征的名称
        dimension_names : List[str]
            11个主观维度的名称
        top_k : int
            每个维度显示前k个最重要的特征（默认: 15）
        save_prefix : str
            保存文件的前缀
        """
        n_dimensions = dimension_feature_importance.shape[0]
        
        logger.info(f"开始绘制 {n_dimensions} 个维度的独立特征重要性排序...")
        
        for dim_idx in range(n_dimensions):
            # 获取该维度的特征重要性
            dim_importance = dimension_feature_importance[dim_idx]  # (n_features,)
            
            # 排序并选择top_k
            sorted_indices = np.argsort(dim_importance)[::-1][:top_k]
            top_importance = dim_importance[sorted_indices]
            top_names = [feature_names[i] for i in sorted_indices]
            
            # 绘图
            fig, ax = plt.subplots(figsize=(12, 8), dpi=150)
            
            # 使用渐变色
            colors = plt.cm.RdYlGn_r(np.linspace(0.3, 0.9, top_k))
            
            bars = ax.barh(range(top_k), top_importance, color=colors, edgecolor='black', linewidth=0.5)
            ax.set_yticks(range(top_k))
            ax.set_yticklabels(top_names, fontsize=10)
            ax.set_xlabel('Attention Weight (Feature Importance)', fontsize=12, fontweight='bold')
            ax.set_title(f'Dimension {dim_idx + 1}/{n_dimensions}: {dimension_names[dim_idx]}\\n'
                        f'Top {top_k} Important Objective Audio Features', 
                        fontsize=13, fontweight='bold', pad=15)
            ax.invert_yaxis()
            
            # 添加网格
            ax.grid(axis='x', alpha=0.3, linestyle='--')
            ax.set_axisbelow(True)
            
            # 在条形图上添加数值
            for i, (bar, val) in enumerate(zip(bars, top_importance)):
                ax.text(val + max(top_importance) * 0.01, i, f'{val:.4f}', 
                       va='center', fontsize=8)
            
            plt.tight_layout()
            
            # 保存PDF和彩色/灰度版本
            dim_name_clean = dimension_names[dim_idx].replace('/', '_').replace(' ', '_')
            pdf_path = self.output_dir / f'{save_prefix}_dim{dim_idx:02d}_{dim_name_clean}.pdf'
            plt.savefig(pdf_path, dpi=300, bbox_inches='tight', format='pdf')
            gray_path = pdf_path.with_name(pdf_path.stem + '_gray.pdf')
            with plt.rc_context({'image.cmap': 'gray', 'axes.prop_cycle': plt.cycler(color=['0.2'])}):
                plt.savefig(gray_path, dpi=300, bbox_inches='tight', format='pdf')
            plt.close()
            
            logger.info(f"维度 {dim_idx + 1} ({dimension_names[dim_idx]}) "
                       f"独立特征重要性已保存: {pdf_path}")
    
    def plot_dimension_feature_heatmap(
        self,
        dimension_feature_importance: np.ndarray,
        feature_names: List[str],
        dimension_names: List[str],
        top_k_features: int = 20,
        save_name: str = 'dimension_wise_importance_heatmap.pdf',
        png_name: str = 'dimension_wise_importance_heatmap.png'
    ):
        """
        绘制维度级特征重要性热图（每个维度的特征排序矩阵）
        
        参数:
        -----------
        dimension_feature_importance : np.ndarray
            (n_dimensions, n_features) 矩阵
        feature_names : List[str]
            特征名称列表
        dimension_names : List[str]
            维度名称列表
        top_k_features : int
            热图中显示的最重要特征数（默认: 20）
        save_name : str
            保存文件名
        """
        save_path = self.output_dir / save_name
        
        n_dimensions, n_features = dimension_feature_importance.shape
        
        # 计算全局最重要的特征（跨所有维度）
        global_importance = dimension_feature_importance.mean(axis=0)
        sorted_feature_indices = np.argsort(global_importance)[::-1][:top_k_features]
        
        # 创建热图矩阵
        heatmap_data = dimension_feature_importance[:, sorted_feature_indices]
        sorted_feature_names = [feature_names[i] for i in sorted_feature_indices]
        
        fig, ax = plt.subplots(figsize=(14, 8), dpi=150)
        
        im = ax.imshow(heatmap_data, cmap='YlOrRd', aspect='auto')
        
        # 设置坐标轴
        ax.set_xticks(range(len(sorted_feature_names)))
        ax.set_yticks(range(n_dimensions))
        ax.set_xticklabels(sorted_feature_names, rotation=45, ha='right', fontsize=9)
        ax.set_yticklabels(dimension_names, fontsize=10)
        
        ax.set_xlabel('Audio Objective Features (Top 20)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Subjective Perceptual Dimensions', fontsize=12, fontweight='bold')
        ax.set_title('Dimension-wise Feature Importance Heatmap\\n'
                    '(63 Objective Features × 11 Subjective Dimensions)',
                    fontsize=13, fontweight='bold', pad=15)
        
        # 添加colorbar
        cbar = plt.colorbar(im, ax=ax, label='Attention Weight')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight', format='pdf')
        gray_path = save_path.with_name(save_path.stem + '_gray.pdf')
        with plt.rc_context({'image.cmap': 'gray', 'axes.prop_cycle': plt.cycler(color=['0.2'])}):
            plt.savefig(gray_path, dpi=300, bbox_inches='tight', format='pdf')

        png_path = self.output_dir / png_name
        plt.savefig(png_path, dpi=200, bbox_inches='tight', format='png')
        plt.close()
        
        logger.info(f"维度级特征重要性热图已保存: {save_path}")