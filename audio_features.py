"""
统一空间音频特征提取模块 - AudioFeatureExtractor

集成所有客观音频特征（60+ 维）：
- 基础双耳线索：IACC、ILD、MSC、ITD
- 频带特征：分频 IACC/MSC/ITD/ILD
- 早晚期特征：能量比、晚期 IACC、衰减
- 频谱特征：谱质心、谱平坦度、Mid/Side、包络相关
- 心理声学特征：A-加权分频能量和相关性
"""

import numpy as np
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal
from typing import Dict, List, Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


class AudioFeatureExtractor:
    """
    统一的空间音频特征提取器 - 提取 60+ 维客观特征。
    
    参数
    -----
    sr : int
        采样率 (Hz)，默认 44100
    n_fft : int
        FFT 大小，默认 2048
    hop_length : int
        帧移，默认 512
    n_mels : int
        Mel 频谱条数，默认 128
    max_delay_ms : float
        ITD/IACC 最大延迟 (ms)，默认 1.0
    device : str
        'cpu' 或 'cuda'，默认 'cpu'
    """
    
    # 11 个主观感知维度 (删除了 Movement Continuity)
    PERCEPTUAL_DIMENSIONS = [
        "Brightness",                    # 1.1 明亮度
        "Fullness/Thickness",            # 1.2 厚重感
        "Clarity",                       # 1.3 清晰度
        "Spectral Balance",              # 1.4 频谱均衡
        "Localization Precision",        # 2.1 定位精准度
        "Source Width",                  # 2.2 声源宽度
        "Source Depth",                  # 2.3 声源深度
        "Envelopment/Immersion",         # 3.1 包围感
        "Externalization",               # 3.2 外化感
        "Reverberation Quality",         # 3.3 混响质量
        "Reverberation Energy",          # 3.4 混响能量
    ]
    
    def __init__(
        self,
        sr: int = 44100,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_mels: int = 128,
        max_delay_ms: float = 1.0,
        device: str = 'cpu'
    ):
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.device = torch.device(device)
        
        # ITD/IACC 延迟设置
        self.max_delay_ms = max_delay_ms
        self.max_delay_samples = int(self.sr * max_delay_ms / 1000.0)
        
        # 频带划分（Hz）
        self.freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        self.freq_bands = [
            (20, 200),          # Band 0
            (200, 1500),        # Band 1
            (1500, 4000),       # Band 2
            (4000, 20000)       # Band 3
        ]
        
        # 生成特征名称
        self._generate_feature_names()
    
    def _generate_feature_names(self):
        """生成所有特征名称列表。"""
        names = []
        
        # 1. 基础双耳线索 (12 个)
        names.extend([
            'iacc_max', 'iacc_at_0', 'iacc_avg', 'iacc_center',
            'ild_mean', 'ild_std', 'ild_max', 'ild_range',
            'msc_mean', 'msc_low_freq', 'msc_mid_freq', 'msc_high_freq',
        ])
        
        # 2. 分频特征 (16 个: 4 × (IACC + MSC + ITD + ILD))
        for band_idx in range(4):
            names.append(f'iacc_band_{band_idx}')
        for band_idx in range(4):
            names.append(f'msc_band_{band_idx}')
        for band_idx in range(4):
            names.append(f'itd_band_{band_idx}')
        for band_idx in range(4):
            names.append(f'ild_band_{band_idx}_mean')
        
        # 3. 早晚期特征 (4 个)
        names.extend([
            'early_to_late_ratio',
            'late_energy',
            'late_iacc',
            'iacc_decline'
        ])
        
        # 4. 频谱特征 (12 个)
        names.extend([
            'spectral_centroid_left', 'spectral_centroid_right', 'spectral_centroid_diff',
            'spectral_flatness_left', 'spectral_flatness_right', 'spectral_flatness_diff',
            'mid_rms', 'side_rms', 'mid_side_ratio',
            'mid_spectral_centroid', 'side_spectral_centroid',
            'envelope_correlation'
        ])
        
        # 5. 心理声学特征 (12 个: 4 × 3)
        for band_idx in range(4):
            names.append(f'psy_energy_band_{band_idx}')
        for band_idx in range(4):
            names.append(f'psy_iacc_band_{band_idx}')
        for band_idx in range(4):
            names.append(f'psy_ild_band_{band_idx}')
        for band_idx in range(4):
            names.append(f'psy_itd_band_{band_idx}')
        for band_idx in range(4):
            names.append(f'psy_msc_band_{band_idx}')
        
        # 6. 其他统计特征
        names.extend([
            'rms_overall', 'rms_left', 'rms_right',
            'diffuseness', 'coherence_mean',
            'energy_mean', 'energy_std'
        ])
        
        self.feature_names = names
        self.n_features = len(names)
    
    def extract(self, audio_path: str) -> Dict[str, np.ndarray]:
        """
        从单个音频文件提取特征。
        
        参数
        -----
        audio_path : str
            音频文件路径
        
        返回
        -----
        Dict[str, np.ndarray]
            特征字典，包含所有 60+ 维特征
        """
        # 加载音频
        y, sr = librosa.load(audio_path, sr=self.sr, mono=False)
        if y.ndim == 1:
            logger.warning(f"{audio_path} 是单声道音频，转换为立体声")
            y = np.array([y, y])
        
        y_left, y_right = y[0], y[1]

        # 先执行全局 A-加权校准，再进行频带划分与心理声学线索提取
        y_left = self._apply_global_a_weighting(y_left)
        y_right = self._apply_global_a_weighting(y_right)
        
        # 计算一次 STFT 并复用幅度谱，避免后续特征重复变换
        stft_left = librosa.stft(y_left, n_fft=self.n_fft, hop_length=self.hop_length)
        stft_right = librosa.stft(y_right, n_fft=self.n_fft, hop_length=self.hop_length)
        S_left, _ = librosa.magphase(stft_left)
        S_right, _ = librosa.magphase(stft_right)
        
        # 计算功率谱
        P_left = S_left ** 2
        P_right = S_right ** 2
        
        features = {}
        
        # 1. 基础双耳线索
        iacc_stats = self._compute_iacc_stats(y_left, y_right)
        features.update(iacc_stats)
        
        ild_stats = self._compute_ild_stats(S_left, S_right)
        features.update(ild_stats)
        
        msc_stats = self._compute_msc_stats(P_left, P_right)
        features.update(msc_stats)
        
        # 2. 分频特征
        band_features = self._compute_band_features(y_left, y_right, S_left, S_right, P_left, P_right)
        features.update(band_features)
        
        # 3. 早晚期特征
        early_late_features = self._compute_early_late_features(y_left, y_right, S_left, S_right)
        features.update(early_late_features)
        
        # 4. 频谱特征
        spectral_features = self._compute_spectral_features(y_left, y_right, S_left, S_right)
        features.update(spectral_features)
        
        # 5. 心理声学特征
        psy_features = self._compute_psy_features(y_left, y_right, S_left, S_right, P_left, P_right)
        features.update(psy_features)
        
        # 6. 其他统计特征
        other_features = self._compute_other_features(y_left, y_right, P_left, P_right, msc_stats)
        features.update(other_features)
        
        return features
    
    def extract_batch(self, audio_paths: List[str]) -> np.ndarray:
        """
        批量提取特征。
        
        参数
        -----
        audio_paths : List[str]
            音频文件路径列表
        
        返回
        -----
        np.ndarray
            特征矩阵，shape (N, n_features)
        """
        features_list = []
        for path in audio_paths:
            feat_dict = self.extract(path)
            feat_vec = np.array([feat_dict[name] for name in self.feature_names])
            features_list.append(feat_vec)
        
        return np.array(features_list)
    
    def _compute_iacc_max(self, y_left: np.ndarray, y_right: np.ndarray) -> float:
        """计算最大 IACC（搜索不同延迟）。
        
        参数
        -----
        y_left, y_right : np.ndarray
            左右声道信号
            
        返回
        -----
        float
            最大互相关系数
        """
        max_delay = min(self.max_delay_samples, len(y_left) // 2)
        
        if max_delay < 1 or len(y_left) < 10:
            # 信号太短，直接返回零延迟相关性
            if len(y_left) >= 2:
                corr = np.corrcoef(y_left, y_right)[0, 1]
                return np.nan_to_num(float(np.abs(corr)), nan=0.0)
            return 0.0
        
        correlations = []
        for d in range(-max_delay, max_delay + 1):
            if d == 0:
                corr = np.corrcoef(y_left, y_right)[0, 1]
            elif d > 0:
                corr = np.corrcoef(y_left[d:], y_right[:-d])[0, 1]
            else:
                corr = np.corrcoef(y_left[:d], y_right[-d:])[0, 1]
            correlations.append(corr)
        
        correlations = np.array(correlations)
        correlations = np.nan_to_num(np.asarray(correlations), nan=0.0, copy=False)
        abs_correlations = np.abs(correlations)

        return float(np.max(abs_correlations))
    
    def _compute_iacc_stats(self, y_left: np.ndarray, y_right: np.ndarray) -> Dict[str, float]:
        """计算 IACC 统计特征。"""
        features = {}
        
        # 计算互相关
        max_delay = self.max_delay_samples
        correlations = []
        delays = list(range(-max_delay, max_delay + 1))
        
        for d in delays:
            if d == 0:
                corr = np.corrcoef(y_left, y_right)[0, 1]
            elif d > 0:
                corr = np.corrcoef(y_left[d:], y_right[:-d])[0, 1]
            else:
                corr = np.corrcoef(y_left[:d], y_right[-d:])[0, 1]
            correlations.append(corr)
        
        correlations = np.array(correlations)
        correlations = np.nan_to_num(np.asarray(correlations), nan=0.0, copy=False)

        # ISO 3382: IACC 使用互相关绝对值，负相关同样表示高度空间相干。
        abs_correlations = np.abs(correlations)
        max_idx = np.argmax(abs_correlations)

        features['iacc_max'] = np.max(abs_correlations)
        features['iacc_at_0'] = abs_correlations[max_delay]
        features['iacc_avg'] = np.mean(abs_correlations)
        features['iacc_center'] = delays[max_idx]
        
        return features
    
    def _compute_ild_stats(self, S_left: np.ndarray, S_right: np.ndarray) -> Dict[str, float]:
        """计算 ILD 统计特征。"""
        features = {}
        
        # 计算每一帧的能量
        energy_left = np.sum(S_left, axis=0)
        energy_right = np.sum(S_right, axis=0)
        
        # 避免除零
        energy_left = np.maximum(energy_left, 1e-10)
        energy_right = np.maximum(energy_right, 1e-10)
        
        # 计算 ILD (dB)
        ild = 20 * np.log10(energy_left / energy_right)
        ild = np.nan_to_num(np.asarray(ild), nan=0.0, copy=False)
        
        features['ild_mean'] = np.mean(ild)
        features['ild_std'] = np.std(ild)
        features['ild_max'] = np.max(ild)
        features['ild_range'] = np.max(ild) - np.min(ild)
        
        return features
    
    def _compute_msc_stats(self, P_left: np.ndarray, P_right: np.ndarray) -> Dict[str, float]:
        """计算 MSC 统计特征。"""
        features = {}
        
        # 计算交叉功率谱密度
        cross_power = np.mean(P_left * P_right, axis=1)
        auto_power_l = np.mean(P_left, axis=1)
        auto_power_r = np.mean(P_right, axis=1)
        
        # 避免除零
        denom = auto_power_l * auto_power_r
        denom = np.maximum(denom, 1e-10)
        
        # MSC = |cross_power|^2 / (auto_power_l * auto_power_r)
        msc = (cross_power ** 2) / denom
        msc = np.clip(msc, 0, 1)
        
        features['msc_mean'] = np.mean(msc)
        
        # 分频 MSC
        freqs = librosa.fft_frequencies(sr=self.sr, n_fft=self.n_fft)
        for band_idx, (f_min, f_max) in enumerate(self.freq_bands):
            mask = (freqs >= f_min) & (freqs < f_max)
            if np.any(mask):
                features[f'msc_band_{band_idx}'] = np.mean(msc[mask])
            else:
                features[f'msc_band_{band_idx}'] = 0.0
        
        features['msc_low_freq'] = features.get('msc_band_0', 0.0)
        features['msc_mid_freq'] = (features.get('msc_band_1', 0.0) + features.get('msc_band_2', 0.0)) / 2
        features['msc_high_freq'] = features.get('msc_band_3', 0.0)
        
        return features
    
    def _compute_band_features(
        self,
        y_left: np.ndarray,
        y_right: np.ndarray,
        S_left: np.ndarray,
        S_right: np.ndarray,
        P_left: np.ndarray,
        P_right: np.ndarray
    ) -> Dict[str, float]:
        """计算分频特征（IACC、MSC、ITD、ILD）。"""
        features = {}
        freqs = librosa.fft_frequencies(sr=self.sr, n_fft=self.n_fft)
        
        # 分频滤波和特征计算
        for band_idx, (f_min, f_max) in enumerate(self.freq_bands):
            # 滤波
            y_left_filt = self._bandpass_filter(y_left, f_min, f_max)
            y_right_filt = self._bandpass_filter(y_right, f_min, f_max)
            
            # 分频 IACC（搜索最大值）
            iacc_max = self._compute_iacc_max(y_left_filt, y_right_filt)
            features[f'iacc_band_{band_idx}'] = iacc_max
            
            # 分频 ITD（所有频段）
            itd_ms = self._compute_itd_ms(y_left_filt, y_right_filt)
            features[f'itd_band_{band_idx}'] = itd_ms
            
            # 分频 ILD
            energy_left = np.sum(np.abs(y_left_filt))
            energy_right = np.sum(np.abs(y_right_filt))
            if energy_left > 1e-10 and energy_right > 1e-10:
                ild_band = 20 * np.log10(energy_left / energy_right)
                features[f'ild_band_{band_idx}_mean'] = np.nan_to_num(np.asarray(ild_band), nan=0.0, copy=False)
            else:
                features[f'ild_band_{band_idx}_mean'] = 0.0
        
        return features
    
    def _compute_early_late_features(
        self,
        y_left: np.ndarray,
        y_right: np.ndarray,
        S_left: np.ndarray,
        S_right: np.ndarray
    ) -> Dict[str, float]:
        """计算早晚期特征。"""
        features = {}
        
        # 早期持续时间 80ms
        early_samples = int(0.08 * self.sr)
        early_samples = min(early_samples, len(y_left))
        
        y_combined = (y_left + y_right) / 2
        
        # 早期能量
        early_energy = np.sum(y_combined[:early_samples] ** 2)
        
        # 晚期能量
        late_energy = np.sum(y_combined[early_samples:] ** 2)
        
        # 早晚期比
        if late_energy > 1e-10:
            features['early_to_late_ratio'] = early_energy / late_energy
        else:
            features['early_to_late_ratio'] = 0.0
        
        features['late_energy'] = late_energy
        
        # 晚期 IACC（搜索最大值）
        if len(y_left[early_samples:]) > 10:
            features['late_iacc'] = self._compute_iacc_max(y_left[early_samples:], y_right[early_samples:])
        else:
            features['late_iacc'] = 0.0
        
        # IACC 衰减（早期也使用最大值）
        if len(y_left[:early_samples]) > 10:
            early_corr = self._compute_iacc_max(y_left[:early_samples], y_right[:early_samples])
        else:
            early_corr = 0.0
        features['iacc_decline'] = early_corr - features['late_iacc']
        
        return features
    
    def _compute_spectral_features(
        self,
        y_left: np.ndarray,
        y_right: np.ndarray,
        S_left: np.ndarray,
        S_right: np.ndarray
    ) -> Dict[str, float]:
        """计算频谱特征。"""
        features = {}
        freqs = librosa.fft_frequencies(sr=self.sr, n_fft=self.n_fft)
        
        # 使用预计算的 S，避免 librosa 在内部重复 STFT
        sc_left = float(np.mean(librosa.feature.spectral_centroid(S=S_left, sr=self.sr)))
        sc_right = float(np.mean(librosa.feature.spectral_centroid(S=S_right, sr=self.sr)))
        
        features['spectral_centroid_left'] = np.nan_to_num(np.asarray(sc_left), nan=0.0, copy=False)
        features['spectral_centroid_right'] = np.nan_to_num(np.asarray(sc_right), nan=0.0, copy=False)
        features['spectral_centroid_diff'] = abs(sc_left - sc_right)
        
        # 使用预计算的 S 计算平坦度，避免重复频谱计算
        sf_left = float(np.mean(librosa.feature.spectral_flatness(S=S_left)))
        sf_right = float(np.mean(librosa.feature.spectral_flatness(S=S_right)))
        
        features['spectral_flatness_left'] = np.clip(sf_left, 0, 1)
        features['spectral_flatness_right'] = np.clip(sf_right, 0, 1)
        features['spectral_flatness_diff'] = abs(sf_left - sf_right)
        
        # Mid/Side 谱
        mid = (S_left + S_right) / 2
        side = (S_left - S_right) / 2
        
        features['mid_rms'] = np.sqrt(np.mean(mid ** 2))
        features['side_rms'] = np.sqrt(np.mean(side ** 2))
        
        if features['mid_rms'] > 1e-10:
            features['mid_side_ratio'] = features['side_rms'] / features['mid_rms']
        else:
            features['mid_side_ratio'] = 0.0
        
        sc_mid = np.sum(freqs[:, np.newaxis] * mid) / np.sum(mid)
        sc_side = np.sum(freqs[:, np.newaxis] * side) / np.sum(side)
        
        features['mid_spectral_centroid'] = np.nan_to_num(np.asarray(sc_mid), nan=0.0, copy=False)
        features['side_spectral_centroid'] = np.nan_to_num(np.asarray(sc_side), nan=0.0, copy=False)
        
        # 包络相关
        envelope_left = np.abs(signal.hilbert(y_left))
        envelope_right = np.abs(signal.hilbert(y_right))
        
        env_corr = np.corrcoef(envelope_left, envelope_right)[0, 1]
        features['envelope_correlation'] = np.nan_to_num(np.asarray(env_corr), nan=0.0, copy=False)
        
        return features
    
    def _compute_psy_features(
        self,
        y_left: np.ndarray,
        y_right: np.ndarray,
        S_left: np.ndarray,
        S_right: np.ndarray,
        P_left: np.ndarray,
        P_right: np.ndarray
    ) -> Dict[str, float]:
        """计算心理声学特征（A-加权后按频带提取 IACC/ILD/ITD/MSC）。"""
        features = {}

        for band_idx, (f_min, f_max) in enumerate(self.freq_bands):
            y_left_filt = self._bandpass_filter(y_left, f_min, f_max)
            y_right_filt = self._bandpass_filter(y_right, f_min, f_max)

            # 能量
            energy_left = float(np.mean(y_left_filt ** 2))
            energy_right = float(np.mean(y_right_filt ** 2))
            energy = (energy_left + energy_right) / 2.0
            features[f'psy_energy_band_{band_idx}'] = np.log10(energy + 1e-10)

            # IACC
            features[f'psy_iacc_band_{band_idx}'] = self._compute_iacc_max(y_left_filt, y_right_filt)

            # ILD
            if energy_left > 1e-12 and energy_right > 1e-12:
                ild_band = 10.0 * np.log10(energy_left / energy_right)
                features[f'psy_ild_band_{band_idx}'] = float(np.nan_to_num(ild_band, nan=0.0))
            else:
                features[f'psy_ild_band_{band_idx}'] = 0.0

            # ITD
            features[f'psy_itd_band_{band_idx}'] = self._compute_itd_ms(y_left_filt, y_right_filt)

            # MSC（该带平均相干）
            nperseg = min(1024, len(y_left_filt), len(y_right_filt))
            if nperseg >= 16:
                freqs_coh, coh = signal.coherence(y_left_filt, y_right_filt, fs=self.sr, nperseg=nperseg)
                band_mask = (freqs_coh >= f_min) & (freqs_coh < min(f_max, self.sr / 2.0))
                if np.any(band_mask):
                    features[f'psy_msc_band_{band_idx}'] = float(np.mean(coh[band_mask]))
                else:
                    features[f'psy_msc_band_{band_idx}'] = 0.0
            else:
                features[f'psy_msc_band_{band_idx}'] = 0.0
        
        return features

    def _apply_global_a_weighting(self, y: np.ndarray) -> np.ndarray:
        """应用 IEC 61672-1 A-加权数字滤波器。"""
        f1 = 20.598997
        f2 = 107.65265
        f3 = 737.86223
        f4 = 12194.217
        a1000 = 1.9997

        nums = [(2 * np.pi * f4) ** 2 * (10 ** (a1000 / 20.0)), 0.0, 0.0, 0.0, 0.0]
        dens = np.polymul([1.0, 4 * np.pi * f4, (2 * np.pi * f4) ** 2], [1.0, 4 * np.pi * f1, (2 * np.pi * f1) ** 2])
        dens = np.polymul(np.polymul(dens, [1.0, 2 * np.pi * f3]), [1.0, 2 * np.pi * f2])

        b, a = signal.bilinear(nums, dens, self.sr)
        return signal.lfilter(b, a, y)
    
    def _compute_other_features(
        self,
        y_left: np.ndarray,
        y_right: np.ndarray,
        P_left: np.ndarray,
        P_right: np.ndarray,
        msc_stats: Dict[str, float]
    ) -> Dict[str, float]:
        """计算其他统计特征。"""
        features = {}
        
        # RMS
        features['rms_overall'] = np.sqrt(np.mean((y_left ** 2 + y_right ** 2) / 2))
        features['rms_left'] = np.sqrt(np.mean(y_left ** 2))
        features['rms_right'] = np.sqrt(np.mean(y_right ** 2))
        
        # 扩散度 (1 - MSC)
        features['diffuseness'] = 1.0 - msc_stats['msc_mean']
        
        # 相干性均值
        features['coherence_mean'] = msc_stats['msc_mean']
        
        # 能量统计
        energy = (y_left ** 2 + y_right ** 2) / 2
        features['energy_mean'] = np.mean(energy)
        features['energy_std'] = np.std(energy)
        
        return features
    
    def _bandpass_filter(
        self,
        y: np.ndarray,
        f_min: float,
        f_max: float,
        order: int = 4
    ) -> np.ndarray:
        """
        应用带通滤波器。
        
        参数
        -----
        y : np.ndarray
            信号
        f_min, f_max : float
            滤波器频率范围 (Hz)
        order : int
            滤波器阶数
        
        返回
        -----
        np.ndarray
            滤波后的信号
        """
        nyquist = self.sr / 2.0
        
        # 防止边界情况
        f_min = max(1, f_min)
        f_max = min(nyquist - 1, f_max)
        
        if f_min >= f_max:
            return y
        
        # 设计 Butterworth 滤波器
        sos = signal.butter(order, [f_min / nyquist, f_max / nyquist], btype='band', output='sos')
        
        # 应用滤波器
        y_filt = signal.sosfilt(sos, y)
        
        return y_filt
    
    def _compute_itd_ms(self, y_left: np.ndarray, y_right: np.ndarray) -> float:
        """
        计算 ITD（毫秒）。
        
        参数
        -----
        y_left, y_right : np.ndarray
            左右声道信号
        
        返回
        -----
        float
            ITD（毫秒）
        """
        max_delay = min(self.max_delay_samples, len(y_left) // 2)
        
        if max_delay < 1:
            return 0.0
        
        correlations = []
        for d in range(-max_delay, max_delay + 1):
            if d == 0:
                corr = np.corrcoef(y_left, y_right)[0, 1]
            elif d > 0:
                corr = np.corrcoef(y_left[d:], y_right[:-d])[0, 1]
            else:
                corr = np.corrcoef(y_left[:d], y_right[-d:])[0, 1]
            correlations.append(corr)
        
        correlations = np.array(correlations)
        correlations = np.nan_to_num(np.asarray(correlations), nan=0.0, copy=False)
        
        # 找到最大相关的延迟
        best_delay_idx = np.argmax(np.abs(correlations))
        best_delay = best_delay_idx - max_delay
        
        # 转换为毫秒
        itd_ms = best_delay * 1000.0 / self.sr
        
        return itd_ms
