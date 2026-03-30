"""
空间音频感知建模系统 - 成对差分主管道

工作流程:
1. 加载配对比较结果（胜/负/平局矩阵）
2. 直接计算 Pairwise 感知增量 Delta_Y（Binaural 相对 Stereo）
3. 提取客观音频特征并计算 Delta_X = X_binaural - X_stereo
4. 使用 Pair-LOOCV 训练注意力 MLP 模型
5. 分析增量预测的相关性、误差和符号一致率
"""

import numpy as np
import pandas as pd
import logging
import argparse
from pathlib import Path
from typing import Dict, Tuple, List
import json

# Import custom modules
from audio_features import AudioFeatureExtractor
from perceptual_mlp import PerceptualMLPTrainer, PerceptualMLP
from pairwise_differential_mlp import PairwiseDifferentialMLPTrainer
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
        device: str = 'cpu',
        use_hybrid_strategy: bool = True,
        best_r_k_csv: str = None,
        max_features: int = 15,
        use_differential_for_all_dims: bool = False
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
        use_hybrid_strategy : bool
            兼容旧参数名。当前固定为成对差分策略。
        best_r_k_csv : str
            Top-K最佳r口径结果CSV路径（用于按维度选择Top-K），可为空
        max_features : int
            最大特征数（用于降维，避免小样本过拟合）
        use_differential_for_all_dims : bool
            兼容旧参数名。当前所有维度统一差分。
        """
        self.audio_dir = Path(audio_dir)
        self.output_dir = Path(output_dir)
        self.max_features = max_features
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.sr = sr
        self.device = device
        self.use_hybrid_strategy = use_hybrid_strategy
        self.best_r_k_csv = best_r_k_csv
        self.use_differential_for_all_dims = use_differential_for_all_dims
        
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
        logger.info("  建模策略: Pairwise Differential（11维统一差分）")
        logger.info(f"  特征提取器: AudioFeatureExtractor (统一版本)")

    @staticmethod
    def compute_pairwise_feature_deltas(X: np.ndarray) -> np.ndarray:
        """
        从按 [B, S, B, S, ...] 排列的特征中构建 Delta_X。

        Delta_X = X_binaural - X_stereo
        """
        X_binaural = X[0::2]
        X_stereo = X[1::2]
        pair_count = min(len(X_binaural), len(X_stereo))
        if pair_count == 0:
            raise ValueError("无法构建成对差分特征：没有有效的 Binaural/Stereo 配对")
        return X_binaural[:pair_count] - X_stereo[:pair_count]
    
    def _align_audio_files_to_bt_indices(
        self,
        audio_files: list,
        bt_sample_indices: np.ndarray
    ) -> list:
        """
        【关键修复1】数据对齐检查与重排序
        
        确保音频文件列表的顺序与BT分值样本索引完全一致。
        
        参数:
        -----------
        audio_files : list
            原始音频文件路径列表（可能无序）
        bt_sample_indices : np.ndarray
            BT模型返回的样本索引（从0到n-1）
        
        返回:
        --------
        aligned_files : list
            重新排序后的音频文件列表
        """
        logger.info("\n" + "="*70)
        logger.info("【数据对齐检查】- 最高优先级")
        logger.info("="*70)
        
        n_bt_samples = len(bt_sample_indices)
        n_audio_files = len(audio_files)
        
        logger.info(f"  BT分值样本数: {n_bt_samples}")
        logger.info(f"  音频文件数: {n_audio_files}")
        
        # 检查1: 数量必须匹配
        if n_bt_samples != n_audio_files:
            raise ValueError(
                f"数据对齐失败！BT样本数({n_bt_samples}) != 音频文件数({n_audio_files})\n"
                f"这会导致特征X与标签Y完全错乱，r值变为负数！"
            )
        
        # 检查2: 文件名提取索引（假设文件名包含样本编号）
        # 示例: "sample_03_binaural.wav" -> 索引3
        import re
        file_indices = []
        for f in audio_files:
            fname = Path(f).stem
            # 尝试提取数字索引
            match = re.search(r'(\d+)', fname)
            if match:
                idx = int(match.group(1))
                file_indices.append(idx)
            else:
                logger.warning(f"  ⚠️ 无法从文件名提取索引: {fname}")
                file_indices.append(-1)
        
        file_indices = np.array(file_indices)
        
        # 检查3: 索引是否连续且覆盖BT索引范围
        if np.any(file_indices < 0):
            logger.warning("  ⚠️ 部分文件无法提取索引，使用原始顺序（风险：可能对齐错误）")
            return audio_files
        
        # 按索引排序
        sorted_order = np.argsort(file_indices)
        aligned_files = [audio_files[i] for i in sorted_order]
        sorted_indices = file_indices[sorted_order]
        
        logger.info(f"  文件索引范围: [{sorted_indices.min()}, {sorted_indices.max()}]")
        logger.info(f"  BT索引范围: [{bt_sample_indices.min()}, {bt_sample_indices.max()}]")
        
        # 检查4: 索引是否对应
        if not np.array_equal(sorted_indices, bt_sample_indices):
            logger.warning("  ⚠️ 文件索引与BT索引不完全匹配！")
            logger.warning(f"    文件: {sorted_indices[:10]}...")
            logger.warning(f"    BT: {bt_sample_indices[:10]}...")
            logger.warning("  将强制使用文件顺序，但可能导致r值异常！")
        else:
            logger.info("  ✓ 对齐检查通过：文件索引与BT索引完全匹配")
        
        return aligned_files
    
    def _select_top_features(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        feature_names: list,
        max_features: int = None
    ) -> Tuple[np.ndarray, list, np.ndarray]:
        """
        【关键修复2】特征选择与降维
        
        从63维特征中选择最重要的10-15维，避免小样本过拟合。
        
        策略:
        - 优先保留关键心理声学特征（IACC, ILD, ITD, MSC）
        - 计算每个特征与所有维度的平均相关性
        - 选择Top-K最相关特征
        
        参数:
        -----------
        X : np.ndarray (n_samples, n_features)
            原始特征矩阵
        Y : np.ndarray (n_samples, n_dims)
            目标标签
        feature_names : list
            特征名称列表
        max_features : int
            保留的最大特征数
        
        返回:
        --------
        X_selected : np.ndarray (n_samples, max_features)
            选择后的特征矩阵
        selected_names : list
            选择的特征名称
        importance_scores : np.ndarray
            特征重要性分数
        """
        if max_features is None:
            max_features = self.max_features
        
        logger.info("\n" + "="*70)
        logger.info("【特征降维】- 避免N<<P过拟合")
        logger.info("="*70)
        
        n_samples, n_features = X.shape
        logger.info(f"  原始: {n_samples} 样本 × {n_features} 特征")
        logger.info(f"  样本:特征比 = 1:{n_features/n_samples:.1f} (严重不足！建议<1:0.2)")
        
        # 定义核心心理声学特征（必选）
        priority_features = [
            'iacc_center', 'iacc_low', 'iacc_high',
            'ild_band_3_mean', 'ild_band_4_mean',
            'itd_band_1', 'itd_band_2',
            'msc_mid_freq', 'msc_high_freq',
            'spectral_centroid_mean', 'spectral_rolloff_mean'
        ]
        
        # 计算每个特征与所有维度的平均绝对相关性
        feature_scores = np.zeros(n_features)
        for i in range(n_features):
            corrs = []
            for j in range(Y.shape[1]):
                if np.std(X[:, i]) > 1e-6 and np.std(Y[:, j]) > 1e-6:
                    r = np.abs(np.corrcoef(X[:, i], Y[:, j])[0, 1])
                    if not np.isnan(r):
                        corrs.append(r)
            feature_scores[i] = np.mean(corrs) if corrs else 0.0
        
        # 优先级提升：核心特征得分+0.1
        for feat_name in priority_features:
            if feat_name in feature_names:
                idx = feature_names.index(feat_name)
                feature_scores[idx] += 0.1
                logger.info(f"    优先特征: {feat_name} (score={feature_scores[idx]:.4f})")
        
        # 选择Top-K
        top_indices = np.argsort(feature_scores)[-max_features:]
        top_indices = np.sort(top_indices)  # 保持原始顺序
        
        X_selected = X[:, top_indices]
        selected_names = [feature_names[i] for i in top_indices]
        importance_scores = feature_scores[top_indices]
        
        logger.info(f"\n  选择后: {n_samples} 样本 × {len(selected_names)} 特征")
        logger.info(f"  样本:特征比 = 1:{len(selected_names)/n_samples:.2f} (改善！)")
        logger.info(f"  选择的特征: {selected_names[:5]}... (共{len(selected_names)}个)")
        logger.info(f"  特征重要性范围: [{importance_scores.min():.4f}, {importance_scores.max():.4f}]")
        
        return X_selected, selected_names, importance_scores
    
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
            提取的特征（已标准化和降维）
        """
        logger.info("\n" + "="*70)
        logger.info("任务 2: 音频特征提取")
        logger.info("="*70)
        
        if len(audio_files) < 2:
            raise ValueError("音频文件数量不足，至少需要 1 对 Binaural/Stereo")
        
        # 提取原始特征
        feature_matrix = self.feature_extractor.extract_batch(audio_files)
        
        # 注意：这里不做标准化！标准化将在LOOCV的每一折中独立进行
        logger.info(f"\n  原始特征范围: [{feature_matrix.min():.2f}, {feature_matrix.max():.2f}]")
        
        self.features = {
            'matrix': feature_matrix,  # 保存原始特征
            'feature_names': self.feature_extractor.feature_names,
            'audio_files': audio_files,
            'scaler': None  # 不再使用全局scaler
        }
        
        logger.info(f"\n特征提取完成（未标准化）")
        logger.info(f"  特征矩阵形状: {feature_matrix.shape}")
        logger.info(f"  说明：标准化将在LOOCV每一折中独立进行，避免数据泄露")
        
        return feature_matrix
    
    def train_perceptual_mlp(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        hidden_dim: int = 16,
        learning_rate: float = 0.001,
        max_epochs: int = 500,
        train_single_dims: bool = True,
        keep_attention_viz_in_hybrid: bool = False,
        feature_names: List[str] = None,
        feature_selection_strategy: str = 'domain_knowledge',
        top_k: int = 8
    ) -> Dict:
        """
        【V4.0+】支持策略切换的单维度独立 MLP 训练。
        
        参数:
        -----------
        X : np.ndarray
            客观特征
        Y : np.ndarray
            主观感知增量（Pairwise Delta_Y）
        hidden_dim : int
            隐藏层维度
        learning_rate : float
            学习率
        max_epochs : int
            最大训练周期数
        train_single_dims : bool
            是否训练单个维度模型（【V4.0】现在默认为 True，强制单维度训练）
        keep_attention_viz_in_hybrid : bool
            是否保留注意力可视化（【V4.0】不再使用）
        feature_names : List[str]
            特征名称列表，用于领域知识路由
        feature_selection_strategy : str
            特征选择策略 ('domain_knowledge' 或 'top_k')
            - 'domain_knowledge': 使用领域知识硬编码特征路由（默认，推荐）
            - 'top_k': 基于数据相关性的动态 Top-K 选择
        top_k : int
            Top-K 策略下选择的特征数（默认: 8）
            
        返回:
        --------
        results : dict
            所有维度的独立 LOOCV 结果
        """
        logger.info("\n" + "="*70)
        strategy_display = {
            'domain_knowledge': '【V4.0】领域知识硬编码特征路由',
            'top_k': f'【动态 Top-K】基于相关性选择 Top-{top_k} 特征'
        }.get(feature_selection_strategy, '未知策略')
        logger.info(f"任务 3: {strategy_display}单维度 MLP 训练")
        logger.info("="*70)
        
        # ========== 样本量检查 ==========
        n_samples, n_features = X.shape
        n_dims = Y.shape[1]
        
        logger.info(f"\n【样本量诊断】")
        logger.info(f"  样本数: {n_samples}")
        logger.info(f"  特征数: {n_features}")
        logger.info(f"  维度数: {n_dims}")
        logger.info(f"  样本:特征比: 1:{n_features/n_samples:.1f} (建议 1:0.05-0.1)")
        logger.info(f"  样本:维度比: 1:{n_dims/n_samples:.2f} (建议 1:3-5)")
        
        if n_samples < 50:
            logger.warning(f"\n⚠️ 样本数过少 ({n_samples} < 50)")
            logger.warning(f"   这会导致 LOOCV 估计方差大、r 值不稳定")
            logger.warning(f"   但为了避免自动特征选择的伪相关，采用领域知识硬编码路由")
        
        if n_samples < n_features:
            logger.warning(f"\n⚠️ 样本数 < 特征数 (小样本高维问题)")
            logger.warning(f"   【V4.0】解决方案: 采用领域知识硬编码特征路由（已启用）")

        logger.info("\n【V4.0】开始单维度独立训练循环（每个维度使用领域知识特征子集）...\n")
        
        # 【V4.0】为每个维度单独训练
        trainer = PerceptualMLPTrainer(
            input_dim=n_features,
            hidden_dim=hidden_dim,
            learning_rate=learning_rate,
            batch_size=4,
            max_epochs=max_epochs,
            device=self.device,
            verbose=True,
            output_mode='differential',
            output_range=(-100, 100)
        )
        
        individual_results = {}
        all_predictions = []
        all_actuals = []
        all_correlations = []
        all_rmse = []
        all_sign_accuracy = []
        
        feature_names_list = feature_names if feature_names is not None else [f"feat_{i}" for i in range(n_features)]
        
        for dim_idx, dim_name in enumerate(PerceptualMLP.PERCEPTUAL_DIM_NAMES):
            logger.info(f"\n{'='*70}")
            logger.info(f"维度 {dim_idx+1}/{n_dims}: {dim_name}")
            logger.info(f"{'='*70}")
            
            try:
                # 为每个维度单独训练，支持策略切换
                dim_results = trainer.train_single_dimension(
                    X=X,
                    Y=Y,
                    dimension_idx=dim_idx,
                    dimension_name=dim_name,
                    feature_names=feature_names_list,
                    feature_selection_strategy=feature_selection_strategy,
                    top_k=top_k
                )
                
                individual_results[dim_name] = dim_results
                
                # 汇总结果
                all_predictions.append(dim_results['predictions'])
                all_actuals.append(dim_results['actual'])
                all_correlations.append(dim_results['correlations'][0] if len(dim_results['correlations']) > 0 else 0.0)
                all_rmse.append(dim_results['rmse'][0] if len(dim_results['rmse']) > 0 else 0.0)
                all_sign_accuracy.append(dim_results['sign_accuracy'][0] if len(dim_results['sign_accuracy']) > 0 else 0.0)
                
                logger.info(f"✓ 维度 '{dim_name}' 训练完成")
                logger.info(f"  相关性: {all_correlations[-1]:.4f}")
                logger.info(f"  RMSE: {all_rmse[-1]:.4f}")
                logger.info(f"  符号一致率: {all_sign_accuracy[-1]:.4f}")
                
            except Exception as e:
                logger.error(f"✗ 维度 '{dim_name}' 训练失败: {e}")
                # Fallback: 使用零结果
                individual_results[dim_name] = None
                all_predictions.append(np.zeros((n_samples, 1)))
                all_actuals.append(np.zeros((n_samples, 1)))
                all_correlations.append(0.0)
                all_rmse.append(float('inf'))
                all_sign_accuracy.append(0.0)
        
        # 【V4.0】汇总所有维度的结果
        logger.info(f"\n{'='*70}")
        logger.info("【结果汇总】")
        logger.info(f"{'='*70}")
        
        # 拼装成矩阵形式 (n_samples × n_dims)
        predictions_array = np.hstack(all_predictions) if all_predictions else np.zeros((n_samples, n_dims))
        actuals_array = np.hstack(all_actuals) if all_actuals else np.zeros((n_samples, n_dims))
        
        mean_correlation = np.mean(all_correlations)
        mean_rmse = np.mean(all_rmse)
        mean_sign_accuracy = np.mean(all_sign_accuracy)

        # 聚合单维度训练得到的注意力重要性，确保后续可导出 feature_importance.csv
        dim_feature_importance_list = []
        for dim_name in PerceptualMLP.PERCEPTUAL_DIM_NAMES:
            dim_res = individual_results.get(dim_name)
            if not isinstance(dim_res, dict):
                continue

            if 'feature_importance' in dim_res:
                dim_feature_importance_list.append(np.asarray(dim_res['feature_importance'], dtype=float))

        global_feature_importance = None
        dimension_feature_importance = None
        if dim_feature_importance_list:
            dimension_feature_importance = np.vstack(dim_feature_importance_list)
            global_feature_importance = dimension_feature_importance.mean(axis=0)
        
        logger.info(f"  平均相关性: {mean_correlation:.4f}")
        logger.info(f"  平均 RMSE: {mean_rmse:.4f}")
        logger.info(f"  平均符号一致率: {mean_sign_accuracy:.4f}")
        
        # 保存到 self.mlp_results
        self.mlp_results['joint'] = {
            'differential_results': {'individual': individual_results},
            'summary': {
                'strategy': 'domain_knowledge_routing',
                'mean_r': mean_correlation,
                'mean_rmse': mean_rmse,
                'mean_sign_accuracy': mean_sign_accuracy,
                'n_dims': n_dims,
                'n_samples': n_samples,
                'n_features': n_features,
                'routing_method': 'physical-prior-hardcoded'
            },
            'dimension_names': PerceptualMLP.PERCEPTUAL_DIM_NAMES,
            'mean_correlation': mean_correlation,
            'strategy': 'domain_knowledge_routing',
            'predictions': predictions_array,
            'actual': actuals_array,
            'correlations': np.array(all_correlations),
            'rmse': np.array(all_rmse),
            'sign_accuracy': np.array(all_sign_accuracy),
            'individual': individual_results,
            'feature_importance': global_feature_importance,
            'dimension_feature_importance': dimension_feature_importance,
        }
        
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
            
            # 检查是否为成对差分策略
            strategy_type = joint_results.get('strategy', 'absolute')
            if strategy_type == 'pairwise_differential':
                logger.info(f"保存{strategy_type}策略结果")
                
                # 创建汇总CSV（成对差分版本）
                summary_data = []
                differential_results = joint_results.get('differential_results', {})

                for dim_name, metrics in differential_results.items():
                    summary_data.append({
                        'dimension_name': dim_name,
                        'strategy': 'pairwise_differential',
                        'correlation': metrics['r'],
                        'rmse': metrics['rmse'],
                        'mae': metrics['mae'],
                        'Sign_Accuracy': metrics.get('sign_accuracy', np.nan)
                    })
                
                results_summary = pd.DataFrame(summary_data)
                results_summary.to_csv(
                    self.output_dir / 'mlp_results_summary.csv',
                    index=False
                )
                
                # 摘要统计
                summary = joint_results.get('summary', {})
                summary_stats = {
                    'strategy': 'pairwise_differential',
                    'mean_correlation': float(summary.get('mean_r', 0)),
                    'mean_rmse': float(summary.get('mean_rmse', 0)),
                    'mean_sign_accuracy': float(summary.get('mean_sign_accuracy', 0)),
                    'n_dimensions': len(summary_data),
                    'n_pairs': int(summary.get('n_pairs', 0))
                }
                
            else:
                # 传统绝对建模格式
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
                    'rmse': joint_results.get('rmse', []),
                    'Sign_Accuracy': joint_results.get('sign_accuracy', [])
                })
                results_summary.to_csv(
                    self.output_dir / 'mlp_results_summary.csv',
                    index=False
                )
                
                # 摘要统计
                summary_stats = {
                    'strategy': 'absolute',
                    'mean_correlation': float(joint_results.get('mean_correlation', 0)),
                    'mean_rmse': float(joint_results.get('mean_rmse', 0)),
                    'n_samples': int(joint_results['predictions'].shape[0]) if 'predictions' in joint_results else 0,
                    'n_dimensions': int(joint_results['predictions'].shape[1]) if 'predictions' in joint_results else 0
                }
            
            # 保存注意力权重（特征重要性）
            if 'feature_importance' in joint_results:
                importance = np.asarray(joint_results['feature_importance'])
                n_importance_features = int(importance.shape[0])
                selected_feature_names = list(self.features.get('selected_feature_names', []))
                raw_feature_names = list(self.features.get('feature_names', []))

                if len(selected_feature_names) == n_importance_features:
                    feature_names = selected_feature_names
                elif len(raw_feature_names) == n_importance_features:
                    feature_names = raw_feature_names
                else:
                    feature_names = [f'feature_{i}' for i in range(n_importance_features)]
                    logger.warning(
                        "特征重要性与特征名维度不一致，使用占位特征名导出 feature_importance.csv"
                    )
                
                # ========== 导出全局特征重要性 ==========
                feature_importance_df = pd.DataFrame({
                    'feature_index': np.arange(len(feature_names)),
                    'feature_name': feature_names,
                    'importance': importance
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
                    n_dim_features = int(dim_importance.shape[1])
                    if len(feature_names) != n_dim_features:
                        feature_names = [f'feature_{i}' for i in range(n_dim_features)]
                        logger.warning(
                            "维度级特征重要性与特征名维度不一致，使用占位特征名导出 dimension_feature_importance.csv"
                        )
                    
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
                matrix = self.features['matrix']
                matrix_feature_names = list(self.features.get('feature_names', []))
                if len(matrix_feature_names) != matrix.shape[1]:
                    matrix_feature_names = [f'feature_{i}' for i in range(matrix.shape[1])]
                    logger.warning(
                        "特征矩阵列数与 feature_names 不一致，使用占位特征名导出 objective_features_all_samples.csv"
                    )
                features_df = pd.DataFrame(
                    matrix,
                    columns=matrix_feature_names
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
            if feature_matrix is not None and len(feature_names) != feature_matrix.shape[1]:
                feature_names = [f'feature_{i}' for i in range(feature_matrix.shape[1])]
                logger.warning("特征矩阵与特征名数量不一致，图表将使用占位特征名")

        # 模型训练用特征名（用于注意力/重要性可视化）
        model_feature_names = self.features.get('selected_feature_names', feature_names)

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
            n_importance_features = int(np.asarray(joint['feature_importance']).shape[0])
            if len(model_feature_names) != n_importance_features:
                model_feature_names = [f'feature_{i}' for i in range(n_importance_features)]
                logger.warning("特征重要性与特征名数量不一致，注意力图将使用占位特征名")

            logger.info("生成特征重要性可视化...")
            visualizer.plot_feature_importance_attention(
                feature_importance=joint['feature_importance'],
                feature_names=model_feature_names,
                top_k=min(20, len(model_feature_names)),
                save_name='feature_importance.pdf'
            )
            
            # 生成每个维度的注意力权重可视化（11张）
            logger.info("生成11个主观维度的注意力权重可视化...")
            visualizer.plot_per_dimension_attention_weights(
                attention_weights=joint.get('attention_weights', np.ones((len(predictions), len(model_feature_names)))),
                feature_names=model_feature_names,
                dimension_names=dimension_names,
                top_k=15,
                figsize=(14, 10)
            )
            
            # 【新增 V3.2.0】生成维度级特征重要性可视化（如果存在独立的维度级注意力权重）
            if 'dimension_feature_importance' in joint:
                logger.info("【V3.2.0】生成维度级独立特征重要性可视化（11张）...")
                visualizer.plot_dimension_wise_feature_importance(
                    dimension_feature_importance=joint['dimension_feature_importance'],
                    feature_names=model_feature_names,
                    dimension_names=dimension_names,
                    top_k=15,
                    save_prefix='dimension_wise_importance'
                )
                
                logger.info("【V3.2.0】生成维度级特征重要性热图...")
                visualizer.plot_dimension_feature_heatmap(
                    dimension_feature_importance=joint['dimension_feature_importance'],
                    feature_names=model_feature_names,
                    dimension_names=dimension_names,
                    top_k_features=20,
                    save_name='dimension_wise_importance_heatmap.pdf'
                )
            
            # 生成所有维度特征重要性热图
            logger.info("生成维度特征重要性热图...")
            visualizer.plot_all_dimensions_heatmap(
                feature_importance=joint['feature_importance'],
                feature_names=model_feature_names,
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


def build_pairwise_delta_labels(comparison_data: Dict[str, Dict[str, np.ndarray]], n_pairs: int) -> np.ndarray:
    """
    从比较矩阵中计算 Pairwise 感知增量 Delta_Y。

    假设样本按 [B, S, B, S, ...] 编号：
    - 偶数索引为 Binaural
    - 奇数索引为 Stereo

        每个维度、每一对将被试离散评分 {-1, 0, 1} 做算术平均，
        作为连续净偏好分数 Delta_Y（回归目标）。

        在聚合计数矩阵下与算术平均等价的实现为：
        Delta_Y = mean([+1]*binaural_wins + [0]*ties + [-1]*stereo_wins)
            = (binaural_wins - stereo_wins) / total_votes

        其中 total_votes = binaural_wins + stereo_wins + ties，
        因而 Delta_Y 严格约束在 [-1, 1]。
    """
    n_dims = len(PerceptualMLP.PERCEPTUAL_DIM_NAMES)
    Y_diff = np.zeros((n_pairs, n_dims), dtype=float)

    for dim_idx, dim_name in enumerate(PerceptualMLP.PERCEPTUAL_DIM_NAMES):
        matrices = comparison_data[dim_name]
        win = matrices['win_matrix']
        lose = matrices['lose_matrix']
        tie = matrices['tie_matrix']

        for pair_idx in range(n_pairs):
            binaural_idx = 2 * pair_idx
            stereo_idx = 2 * pair_idx + 1

            # 三分制投票统计
            # - binaural_wins: Binaural 相对 Stereo 的胜票数
            # - stereo_wins:   Stereo 相对 Binaural 的胜票数
            # - ties:          平票数
            binaural_wins = win[binaural_idx, stereo_idx] + lose[stereo_idx, binaural_idx]
            stereo_wins = win[stereo_idx, binaural_idx] + lose[binaural_idx, stereo_idx]
            ties = tie[binaural_idx, stereo_idx] + tie[stereo_idx, binaural_idx]

            total_votes = binaural_wins + stereo_wins + ties
            if total_votes > 0:
                delta = (binaural_wins - stereo_wins) / total_votes
                Y_diff[pair_idx, dim_idx] = float(np.clip(delta, -1.0, 1.0))
            else:
                Y_diff[pair_idx, dim_idx] = 0.0

    return Y_diff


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
    
    if args.sample_count % 2 != 0:
        raise ValueError("sample-count 必须为偶数，才能构成 Binaural/Stereo 成对样本")
    n_pairs = args.sample_count // 2

    # 直接构建 Pairwise 感知增量标签 Delta_Y
    Y_diff = build_pairwise_delta_labels(comparison_data, n_pairs=n_pairs)
    logger.info(f"Delta_Y 形状: {Y_diff.shape} (pairs × dimensions)")
    
    # 提取音频特征
    audio_files = sorted(list(Path(args.audio_dir).glob('*.wav')))
    if len(audio_files) < args.sample_count:
        logger.error(f"音频文件不足：期望 {args.sample_count}，实际 {len(audio_files)}")
        return
    
    X_features = system.extract_audio_features(
        audio_files[:args.sample_count],
        is_binaural=True
    )

    # 构建 Pairwise 客观特征增量 Delta_X
    X_diff = system.compute_pairwise_feature_deltas(X_features)
    logger.info(f"Delta_X 形状: {X_diff.shape} (pairs × features)")

    # 特征名称（用于剔除无效特征与降维）
    feature_names = system.features.get('feature_names', [])
    if not feature_names or len(feature_names) != X_diff.shape[1]:
        logger.warning(
            "feature_names 缺失或与 Delta_X 维度不一致，使用占位特征名继续流程"
        )
        feature_names = [f"feature_{i}" for i in range(X_diff.shape[1])]
    original_feature_names = list(feature_names)

    # 1. 剔除毒性特征
    toxic_features = ['late_energy', 'early_to_late_ratio']
    valid_indices = [
        i for i, name in enumerate(feature_names)
        if name not in toxic_features
    ]

    if len(valid_indices) < len(feature_names):
        removed = [
            name for name in feature_names
            if name in toxic_features
        ]
        X_diff = X_diff[:, valid_indices]
        feature_names = [feature_names[i] for i in valid_indices]
        logger.info(
            f"已剔除毒性特征 {removed}，剩余特征数: {len(feature_names)}"
        )
    else:
        logger.info("未检测到需剔除的毒性特征（late_energy / early_to_late_ratio）")

    # 保留原始特征名给原始矩阵导出，训练阶段使用去毒后的完整差分特征
    system.features['feature_names'] = original_feature_names
    system.features['selected_feature_names'] = list(feature_names)
    logger.info(f"去毒后 Delta_X 形状: {X_diff.shape} (pairs × features)")

    if X_diff.shape[0] != Y_diff.shape[0]:
        raise ValueError(
            f"Pair 数不一致：Delta_X={X_diff.shape[0]}，Delta_Y={Y_diff.shape[0]}"
        )
    
    # 训练 MLP 模型
    mlp_results = system.train_perceptual_mlp(
        X=X_diff,
        Y=Y_diff,
        hidden_dim=16,
        learning_rate=0.001,
        max_epochs=300,
        train_single_dims=True,
        feature_names=feature_names,
        feature_selection_strategy='domain_knowledge',  # 可改为 'top_k'
        top_k=8
    )

    # Comprehensive Baseline Comparison:
    # 在完全相同的 Delta_X / Delta_Y 和领域知识路由下，
    # 将 Attention MLP 与主流 sklearn 回归器/分类器做公平的 Sign Accuracy 对比。
    mlp_results_df = pd.DataFrame({
        'dimension_name': mlp_results['joint']['dimension_names'],
        'Sign_Accuracy': mlp_results['joint']['sign_accuracy']
    })

    baseline_trainer = PairwiseDifferentialMLPTrainer(verbose=True, device=args.device)
    baseline_trainer.feature_names = list(feature_names)
    baseline_trainer.baseline_feature_selection_strategy = 'domain_knowledge'
    baseline_trainer.baseline_top_k = 8

    baseline_comparison_df = baseline_trainer.run_comprehensive_baseline_comparison(
        X=X_diff,
        Y=Y_diff,
        dimension_names=mlp_results['joint']['dimension_names'],
        mlp_results_df=mlp_results_df
    )

    baseline_comparison_path = system.output_dir / 'baseline_comparison.csv'
    baseline_comparison_df.to_csv(baseline_comparison_path, encoding='utf-8-sig')

    logger.info("\n%s", '=' * 70)
    logger.info("Comprehensive Baseline Comparison")
    logger.info("%s", '=' * 70)
    logger.info("\n%s", baseline_comparison_df.to_string(float_format=lambda value: f'{value:.4f}'))
    logger.info("baseline_comparison.csv 已保存到: %s", baseline_comparison_path)
    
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
