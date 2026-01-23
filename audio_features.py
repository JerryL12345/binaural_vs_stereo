"""
空间音频分析音频特征提取模块
使用滑动窗口聚合实现 IACC、ILD 和频谱特征。

特征:
- IACC (互相关系数): 空间相关性度量
- ILD (电平差): 双耳强度差
- 频谱特征: 质心、平坦度、RMS 能量
"""

import numpy as np
import librosa
import torch
import torch.nn.functional as F
from typing import Tuple, Dict
import logging

logger = logging.getLogger(__name__)


class AudioFeatureExtractor:
    """
    使用滑动窗口分析提取空间音频特征。
    
    参数:
    -----------
    sr : int
        采样率 (默认: 44100)
    window_duration : float
        窗口持续时间（秒） (默认: 1.0)
    overlap : float
        窗口间的重叠比例 (默认: 0.0)
    device : str
        'cpu' 或 'cuda'
    """
    
    # ===== 主观维度术语表 =====
    # Timbral Quality (音质)
    BRIGHTNESS = "Brightness"  # 1.1 明亮度
    FULLNESS_THICKNESS = "Fullness/Thickness"  # 1.2 厚重感
    CLARITY = "Clarity"  # 1.3 清晰度
    SPECTRAL_BALANCE = "Spectral Balance"  # 1.4 频谱均衡
    
    # Localization (定位)
    LOCALIZATION_PRECISION = "Localization Precision"  # 2.1 定位精准度
    MOVEMENT_CONTINUITY = "Movement Continuity"  # 2.2 移动连续性
    SOURCE_WIDTH = "Source Width"  # 2.3 声源宽度/ASW
    SOURCE_DEPTH = "Source Depth"  # 2.4 声源深度
    
    # Spatial Impression (空间感)
    ENVELOPMENT_IMMERSION = "Envelopment/Immersion"  # 3.1 包围感/沉浸感
    EXTERNALIZATION = "Externalization"  # 3.2 声音外化感
    REVERBERATION_QUALITY = "Reverberation Quality"  # 3.3 混响质量
    REVERBERATION_ENERGY = "Reverberation Energy"  # 3.4 混响能量
    
    PERCEPTUAL_DIMENSIONS = [
        # Timbral Quality
        BRIGHTNESS,
        FULLNESS_THICKNESS,
        CLARITY,
        SPECTRAL_BALANCE,
        # Localization
        LOCALIZATION_PRECISION,
        MOVEMENT_CONTINUITY,
        SOURCE_WIDTH,
        SOURCE_DEPTH,
        # Spatial Impression
        ENVELOPMENT_IMMERSION,
        EXTERNALIZATION,
        REVERBERATION_QUALITY,
        REVERBERATION_ENERGY,
    ]
    
    def __init__(
        self,
        sr: int = 44100,
        window_duration: float = 1.0,
        overlap: float = 0.0,
        device: str = 'cpu'
    ):
        self.sr = sr
        self.window_duration = window_duration
        self.overlap = overlap
        self.device = torch.device(device)
        
        self.window_size = int(sr * window_duration)
        self.hop_length = int(self.window_size * (1 - overlap))
        
    def extract_features(
        self,
        audio_path: str,
        is_binaural: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        从音频文件提取所有特征。
        
        参数:
        -----------
        audio_path : str
            音频文件路径
        is_binaural : bool
            如果为 True，期望立体声音频（L/R 通道作为双耳对）
            
        返回:
        --------
        features : dict
            特征名称作为键，(n_features,) 数组作为值的字典
        """
        # 加载音频
        y, sr_loaded = librosa.load(audio_path, sr=self.sr, mono=False)
        
        # 确保立体声
        if y.ndim == 1:
            logger.warning(f"音频是单声道，复制为立体声: {audio_path}")
            y = np.vstack([y, y])
        elif y.shape[0] != 2:
            raise ValueError(f"期望 2 个通道，得到 {y.shape[0]}")
        
        # 使用滑动窗口提取特征（向量化实现）
        total_len = y.shape[1]
        if total_len < self.window_size:
            raise ValueError(f"音频长度不足一个窗口: {total_len} < {self.window_size}")
        n_frames = 1 + (total_len - self.window_size) // self.hop_length

        # 构造帧矩阵: 形状 (frame_len, n_frames)
        # 使用 librosa 的帧化保持与 hop_length 对齐
        left = y[0]
        right = y[1]
        frames_L = librosa.util.frame(left, frame_length=self.window_size, hop_length=self.hop_length)
        frames_R = librosa.util.frame(right, frame_length=self.window_size, hop_length=self.hop_length)

        # 1) ILD：每帧 RMS 比值的 dB
        rms_L = np.sqrt(np.mean(frames_L ** 2, axis=0)) + 1e-8
        rms_R = np.sqrt(np.mean(frames_R ** 2, axis=0)) + 1e-8
        ild_frames = 20.0 * np.log10(rms_L / rms_R)

        # 2) IACC：±1ms 范围最大相关系数（向量化按延迟循环，帧并行）
        max_delay_samples = int(1.0 * self.sr / 1000)
        # 归一化每帧
        norm_L = (frames_L - frames_L.mean(axis=0, keepdims=True)) / (frames_L.std(axis=0, keepdims=True) + 1e-8)
        norm_R = (frames_R - frames_R.mean(axis=0, keepdims=True)) / (frames_R.std(axis=0, keepdims=True) + 1e-8)
        # 收集各延迟相关系数，形状 (n_delays, n_frames)
        corr_stack = []
        for d in range(-max_delay_samples, max_delay_samples + 1):
            if d >= 0:
                # 对齐后计算均值相关
                prod = norm_L[: self.window_size - d, :] * norm_R[d: self.window_size, :]
            else:
                prod = norm_L[-d: self.window_size, :] * norm_R[: self.window_size + d, :]
            corr_stack.append(prod.mean(axis=0))
        corr_stack = np.stack(corr_stack, axis=0)
        iacc_frames = np.clip(np.max(np.abs(corr_stack), axis=0), 0.0, 1.0)

        # 3) 频谱特征：使用 STFT 对齐窗口/跳步
        downmix = (left + right) * 0.5
        # STFT 并用特征函数（center=False 保持与帧对齐）
        S = librosa.stft(downmix, n_fft=self.window_size, hop_length=self.hop_length, center=False)
        mag = np.abs(S)
        spec_centroid_series = librosa.feature.spectral_centroid(S=mag, sr=self.sr)[0]
        spec_flatness_series = librosa.feature.spectral_flatness(S=mag)[0]
        rms_energy_series = librosa.feature.rms(S=mag)[0]

        # 如果帧数因边界差异略有不同，进行安全截断对齐
        target_frames = n_frames
        def _align(x):
            return x[:target_frames] if x.shape[0] >= target_frames else np.pad(x, (0, target_frames - x.shape[0]), mode='edge')

        iacc_frames = _align(iacc_frames)
        ild_frames = _align(ild_frames)
        spec_centroid_frames = _align(spec_centroid_series)
        spec_flatness_frames = _align(spec_flatness_series)
        rms_energy_frames = _align(rms_energy_series)

        # 聚合统计
        features = {
            # IACC 特征
            'iacc_mean': float(np.mean(iacc_frames)),
            'iacc_std': float(np.std(iacc_frames)),

            # ILD 特征
            'ild_mean': float(np.mean(ild_frames)),
            'ild_std': float(np.std(ild_frames)),

            # 频谱质心 (明亮度)
            'spec_centroid_mean': float(np.mean(spec_centroid_frames)),
            'spec_centroid_std': float(np.std(spec_centroid_frames)),

            # 频谱平坦度 (音调 vs 噪声样)
            'spec_flatness_mean': float(np.mean(spec_flatness_frames)),
            'spec_flatness_std': float(np.std(spec_flatness_frames)),

            # RMS 能量
            'rms_energy_mean': float(np.mean(rms_energy_frames)),
            'rms_energy_std': float(np.std(rms_energy_frames)),
        }

        logger.info(f"从 {audio_path} 提取了 {int(target_frames)} 帧 (向量化)")

        return features
    
    def _compute_iacc(self, left: np.ndarray, right: np.ndarray, max_delay_ms: float = 1.0) -> float:
        """
        计算互相关系数 (IACC)。
        
        IACC 衡量 ±max_delay_ms 内左右声道之间的相关性。
        更高的值表示更相关/空间信息更多。
        
        参数:
        -----------
        left : np.ndarray
            左声道音频
        right : np.ndarray
            右声道音频
        max_delay_ms : float
            最大延迟搜索范围（毫秒）
            
        返回:
        --------
        iacc : float
            范围 [-1, 1] 内的最大交叉相关系数
        """
        # 转换为 torch 以在 GPU 上加速（如果可用）
        left_t = torch.tensor(left, dtype=torch.float32, device=self.device)
        right_t = torch.tensor(right, dtype=torch.float32, device=self.device)
        
        # 归一化
        left_t = (left_t - left_t.mean()) / (left_t.std() + 1e-8)
        right_t = (right_t - right_t.mean()) / (right_t.std() + 1e-8)
        
        # 计算最大延迟样本数
        max_delay_samples = int(max_delay_ms * self.sr / 1000)
        
        # 计算各延迟的交叉相关
        correlations = []
        for delay in range(-max_delay_samples, max_delay_samples + 1):
            if delay >= 0:
                corr = torch.mean(left_t[:-delay or None] * right_t[delay:])
            else:
                corr = torch.mean(left_t[-delay:] * right_t[:delay])
            correlations.append(corr.item())
        
        # 返回最大绝对相关值
        iacc = float(np.max(np.abs(correlations)))
        return np.clip(iacc, 0, 1)
    
    def _compute_ild(self, left: np.ndarray, right: np.ndarray) -> float:
        """
        计算互相关系数 (ILD)。
        
        ILD 是左右声道之间的 RMS 能量差。
        单位: dB
        
        参数:
        -----------
        left : np.ndarray
            左声道音频
        right : np.ndarray
            右声道音频
            
        返回:
        --------
        ild : float
            ILD（dB）（正值表示左声道更响，负值表示右声道更响）
        """
        rms_left = np.sqrt(np.mean(left ** 2)) + 1e-8
        rms_right = np.sqrt(np.mean(right ** 2)) + 1e-8
        
        ild_db = 20 * np.log10(rms_left / rms_right)
        return float(ild_db)
    
    def extract_batch(
        self,
        audio_paths: list,
        is_binaural: bool = True
    ) -> np.ndarray:
        """
        从多个音频文件提取特征。
        
        参数:
        -----------
        audio_paths : list
            音频文件路径列表
        is_binaural : bool
            音频是否为双耳
            
        返回:
        --------
        feature_matrix : np.ndarray (n_samples, n_features)
            堆叠的特征向量
        """
        feature_list = []
        feature_names = None
        
        for audio_path in audio_paths:
            try:
                features = self.extract_features(audio_path, is_binaural)
                if feature_names is None:
                    feature_names = list(features.keys())
                feature_vector = np.array([features[name] for name in feature_names])
                feature_list.append(feature_vector)
            except Exception as e:
                logger.error(f"处理 {audio_path} 出错: {e}")
                continue
        
        feature_matrix = np.vstack(feature_list)
        self.feature_names = feature_names
        
        logger.info(f"从 {len(feature_list)} 个文件提取了特征. 形状: {feature_matrix.shape}")
        
        return feature_matrix
