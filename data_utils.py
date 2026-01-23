"""
数据管理和实用工具
处理从 CSV/JSON 加载比较矩阵并组织音频文件路径。
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from typing import Dict, Tuple, List
import logging

logger = logging.getLogger(__name__)


class ComparisonDataManager:
    """
    管理配对比较数据的加载和验证。
    """
    
    @staticmethod
    def load_from_csv(
        win_csv: str,
        lose_csv: str,
        tie_csv: str
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        从 CSV 文件加载比较矩阵。
        
        预期格式: 尺寸为 (n_items, n_items) 的 CSV，其中
        每个单元格 (i,j) 包含比较次数。
        
        参数:
        -----------
        win_csv : str
            胜利矩阵 CSV 的路径
        lose_csv : str
            失败矩阵 CSV 的路径
        tie_csv : str
            平局矩阵 CSV 的路径
            
        返回:
        --------
        win_matrix, lose_matrix, tie_matrix : np.ndarray
        """
        win_matrix = pd.read_csv(win_csv, index_col=0).values
        lose_matrix = pd.read_csv(lose_csv, index_col=0).values
        tie_matrix = pd.read_csv(tie_csv, index_col=0).values
        
        logger.info(f"已加载比较矩阵")
        logger.info(f"  形状: {win_matrix.shape}")
        
        return win_matrix, lose_matrix, tie_matrix
    
    @staticmethod
    def load_from_json(json_path: str) -> Dict[str, np.ndarray]:
        """
        从单个 JSON 文件加载所有比较矩阵。
        
        预期的 JSON 结构:
        {
            "dimension_1": {
                "win": [[...], [...], ...],
                "lose": [[...], [...], ...],
                "tie": [[...], [...], ...]
            },
            ...
        }
        
        参数:
        -----------
        json_path : str
            JSON 文件的路径
            
        返回:
        --------
        comparison_data : dict
            以维度名称为键的字典
        """
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        comparison_data = {}
        for dim_name, matrices in data.items():
            comparison_data[dim_name] = {
                'win_matrix': np.array(matrices['win']),
                'lose_matrix': np.array(matrices['lose']),
                'tie_matrix': np.array(matrices['tie'])
            }
        
        logger.info(f"从 {json_path} 加载比较数据")
        logger.info(f"  维度: {list(comparison_data.keys())}")
        
        return comparison_data
    
    @staticmethod
    def validate_matrices(
        win_matrix: np.ndarray,
        lose_matrix: np.ndarray,
        tie_matrix: np.ndarray
    ) -> bool:
        """
        验证比较矩阵。
        
        检查:
        - 所有矩阵具有相同的形状
        - 矩阵是正方形
        - 对角线元素为零
        - 所有元素为非负
        
        返回:
        --------
        is_valid : bool
        """
        # 形状检查
        if not (win_matrix.shape == lose_matrix.shape == tie_matrix.shape):
            logger.error("矩阵形状不匹配")
            return False
        
        if win_matrix.shape[0] != win_matrix.shape[1]:
            logger.error("矩阵不是正方形")
            return False
        
        # 对角线检查
        if not (np.all(np.diag(win_matrix) == 0) and
                np.all(np.diag(lose_matrix) == 0) and
                np.all(np.diag(tie_matrix) == 0)):
            logger.error("对角线元素不为零")
            return False
        
        # 非负性检查
        if not (np.all(win_matrix >= 0) and
                np.all(lose_matrix >= 0) and
                np.all(tie_matrix >= 0)):
            logger.error("矩阵中发现负值")
            return False
        
        logger.info("矩阵验证通过")
        return True


class AudioFileOrganizer:
    """
    按类别组织和管理音频文件路径。
    """
    
    SIGNAL_CATEGORIES = ['Film', 'Pop', 'Classical']
    RENDERING_MODES = ['Binaural', 'Stereo']
    
    def __init__(self, audio_dir: str):
        """
        初始化组织器。
        
        预期的目录结构:
        audio_dir/
        ├── Binaural/
        │   ├── Film_001.wav
        │   ├── Film_002.wav
        │   ├── Pop_001.wav
        │   └── ...
        └── Stereo/
            ├── Film_001.wav
            ├── Film_002.wav
            ├── Pop_001.wav
            └── ...
        """
        self.audio_dir = Path(audio_dir)
        self.files_by_category = self._organize_files()
    
    def _organize_files(self) -> Dict[str, List[Path]]:
        """按类别和模式组织音频文件。"""
        organized = {}
        
        for rendering_mode in self.RENDERING_MODES:
            mode_dir = self.audio_dir / rendering_mode
            if not mode_dir.exists():
                logger.warning(f"找不到目录: {mode_dir}")
                continue
            
            for signal_category in self.SIGNAL_CATEGORIES:
                key = f"{rendering_mode}_{signal_category}"
                wav_files = sorted(
                    mode_dir.glob(f"{signal_category}_*.wav"),
                    key=lambda p: self._extract_number(p.stem)
                )
                organized[key] = wav_files
                logger.info(f"为 {key} 找到 {len(wav_files)} 个文件")
        
        return organized
    
    @staticmethod
    def _extract_number(filename: str) -> int:
        """从文件名中提取数字，例如 'Film_001' -> 1."""
        try:
            return int(filename.split('_')[-1])
        except ValueError:
            return 0
    
    def get_files_for_rendering_mode(self, mode: str) -> Dict[str, List[Path]]:
        """获取特定渲染模式的所有文件。"""
        result = {}
        for key, files in self.files_by_category.items():
            if key.startswith(mode):
                result[key] = files
        return result
    
    def get_files_for_category(self, category: str) -> Dict[str, List[Path]]:
        """获取特定信号类别的所有文件。"""
        result = {}
        for key, files in self.files_by_category.items():
            if key.endswith(category):
                result[key] = files
        return result
    
    def get_all_files_as_list(self) -> List[Path]:
        """获取所有音频文件作为平面列表。"""
        all_files = []
        for files in self.files_by_category.values():
            all_files.extend(files)
        return sorted(all_files)


class BehaviorDataManager:
    """
    管理主观听觉测试数据。
    """
    
    @staticmethod
    def create_bt_score_matrix(
        samples_metadata: pd.DataFrame,
        bt_scores: Dict[str, np.ndarray]
    ) -> pd.DataFrame:
        """
        创建结合音频元数据和 BT 分值的 DataFrame。
        
        参数:
        -----------
        samples_metadata : pd.DataFrame
            每个音频样本的元数据
        bt_scores : dict
            每个维度的 BT 分值
            
        返回:
        --------
        combined_df : pd.DataFrame
        """
        combined_df = samples_metadata.copy()
        
        for dim_name, scores in bt_scores.items():
            combined_df[f'bt_score_{dim_name}'] = scores
        
        return combined_df
    
    @staticmethod
    def save_results_summary(
        output_file: str,
        bt_results: Dict,
        mlp_results: Dict,
        feature_names: List[str]
    ) -> None:
        """
        保存所有结果的综合摘要。
        
        参数:
        -----------
        output_file : str
            输出 JSON 文件的路径
        bt_results : dict
            BT 模型结果
        mlp_results : dict
            MLP 模型结果
        feature_names : list
            音频特征的名称
        """
        summary = {
            'bt_models': {
                dim_name: {
                    'alpha': float(results.get('alpha', 0)),
                    'n_items': int(results.get('n_items', 0))
                }
                for dim_name, results in bt_results.items()
            },
            'mlp_performance': {
                'mean_correlation': float(mlp_results.get('mean_correlation', 0)),
                'mean_rmse': float(mlp_results.get('mean_rmse', 0)),
                'n_samples': int(mlp_results['predictions'].shape[0]),
                'n_dimensions': int(mlp_results['predictions'].shape[1])
            },
            'features': feature_names
        }
        
        with open(output_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"已将结果摘要保存到 {output_file}")
