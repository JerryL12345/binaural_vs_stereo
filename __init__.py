"""
空间音频感知建模系统
=====================================

用于分析空间音频感知的综合 Python 框架，
使用 Davidson-BT 统计建模、特征提取和深度学习。

模块:
- davidson_bt_model: 通过 BT 模型进行贝叶斯比较判断
- audio_features: 客观音频特征提取 (IACC, ILD, 频谱)
- perceptual_mlp: 将特征映射到感知维度的神经网络
- main_pipeline: 完整系统编排
- data_utils: 数据加载和管理
- config: 配置管理

示例:
    from spatial_audio_system import SpatialAudioPerceptualSystem
    
    system = SpatialAudioPerceptualSystem(
        audio_dir='./audio_samples',
        output_dir='./results'
    )
    
    # 从配对比较数据拟合 BT 模型
    bt_results = system.fit_bt_models(comparison_data)
    
    # 提取客观特征
    X = system.extract_audio_features(audio_files)
    
    # 使用 LOOCV 训练 MLP
    results = system.train_perceptual_mlp(X, Y_bt_scores)
"""

__version__ = '1.0.0'
__author__ = 'Jiarui_Liang'
__email__ = '1429343846@qq.com'

# 核心导入
from davidson_bt_model import DavidsonBTExtended
from audio_features import AudioFeatureExtractor
from perceptual_mlp import PerceptualMLP, PerceptualMLPTrainer
from main_pipeline import SpatialAudioPerceptualSystem
from data_utils import (
    ComparisonDataManager,
    AudioFileOrganizer,
    BehaviorDataManager
)
from config import SystemConfig

__all__ = [
    'DavidsonBTExtended',
    'AudioFeatureExtractor',
    'PerceptualMLP',
    'PerceptualMLPTrainer',
    'SpatialAudioPerceptualSystem',
    'ComparisonDataManager',
    'AudioFileOrganizer',
    'BehaviorDataManager',
    'SystemConfig',
]
