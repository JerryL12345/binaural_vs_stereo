#!/usr/bin/env python
"""
生成示例数据脚本 - 用于系统测试和演示
生成虚拟的配对比较数据、主观评分和音频样本
"""

import numpy as np
import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 12 个感知维度
DIMENSIONS = [
    "Brightness",
    "Fullness/Thickness",
    "Clarity",
    "Spectral Balance",
    "Localization Precision",
    "Movement Continuity",
    "Source Width",
    "Source Depth",
    "Envelopment/Immersion",
    "Externalization",
    "Reverberation Quality",
    "Spatial Depth"
]


def generate_dummy_comparison_data(n_samples: int = 24, output_dir: str = './data', 
                                  with_labels: bool = True) -> str:
    """
    生成虚拟配对比较数据
    
    参数:
    -----------
    n_samples : int
        样本数量
    output_dir : str
        输出目录
    with_labels : bool
        是否生成类别标签（可绕过K-means聚类）
        
    返回:
    --------
    csv_path : str
        生成的 CSV 文件路径
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    logger.info(f"生成 {n_samples} 个样本的配对比较数据...")
    if with_labels:
        logger.info("  包含预定义类别标签（可跳过K-means聚类）")
    
    # 生成样本的类别标签（前半部分binaural，后半部分stereo）
    sample_labels = {}
    if with_labels:
        mid_point = n_samples // 2
        for i in range(n_samples):
            sample_labels[i] = 'binaural' if i < mid_point else 'stereo'
        logger.info(f"  样本0-{mid_point-1}: binaural")
        logger.info(f"  样本{mid_point}-{n_samples-1}: stereo")
    
    data = []
    
    # 为每个维度生成配对比较
    for dim_name in DIMENSIONS:
        # 生成随机比较结果
        n_comparisons = n_samples * (n_samples - 1) // 4  # 减少冗余
        
        for _ in range(n_comparisons):
            i = np.random.randint(0, n_samples)
            j = np.random.randint(0, n_samples)
            
            if i != j:
                result = np.random.choice(['win', 'lose', 'tie'], p=[0.4, 0.4, 0.2])
                row = {
                    'dimension': dim_name,
                    'sample_i': i,
                    'sample_j': j,
                    'result': result
                }
                
                # 添加类别标签
                if with_labels:
                    row['category_i'] = sample_labels[i]
                    row['category_j'] = sample_labels[j]
                
                data.append(row)
    
    df = pd.DataFrame(data)
    
    csv_path = Path(output_dir) / 'comparison_data.csv'
    df.to_csv(csv_path, index=False)
    
    logger.info(f"已生成 {len(df)} 条比较记录")
    if with_labels:
        logger.info(f"  列: dimension, sample_i, sample_j, result, category_i, category_j")
    else:
        logger.info(f"  列: dimension, sample_i, sample_j, result")
    logger.info(f"已保存到: {csv_path}")
    
    return str(csv_path)




def generate_dummy_audio_files(n_samples: int = 24, duration: float = 2.0, 
                               output_dir: str = './audio_samples') -> str:
    """
    生成虚拟 WAV 音频文件
    
    参数:
    -----------
    n_samples : int
        样本数量
    duration : float
        每个样本的时长（秒）
    output_dir : str
        输出目录
        
    返回:
    --------
    audio_dir : str
        音频目录路径
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    logger.info(f"生成 {n_samples} 个虚拟 WAV 文件 ({duration}s)...")
    
    try:
        from scipy.io import wavfile
    except ImportError:
        logger.error("需要 scipy 库来生成 WAV 文件")
        logger.error("请运行: pip install scipy")
        return output_dir
    
    sr = 44100  # 采样率
    n_frames = int(duration * sr)
    
    for i in range(n_samples):
        # 生成随机噪声和正弦波混合
        t = np.arange(n_frames) / sr
        
        # 不同的频率组合
        freqs = [440 * (i // 12 + 1), 880 * (i // 12 + 1)]
        
        # 生成左右声道
        audio = np.zeros((n_frames, 2), dtype=np.float32)
        
        for ch in range(2):
            noise = np.random.randn(n_frames) * 0.1
            
            for freq in freqs:
                audio[:, ch] += np.sin(2 * np.pi * freq * t) * 0.1
            
            audio[:, ch] += noise
        
        # 归一化
        max_val = np.abs(audio).max()
        audio = audio / (max_val + 1e-6) * 0.9
        
        # 转换为 int16
        audio_int16 = (audio * 32767).astype(np.int16)
        
        # 保存
        file_path = Path(output_dir) / f'sample_{i:03d}.wav'
        wavfile.write(str(file_path), sr, audio_int16)
        
        if (i + 1) % 5 == 0:
            logger.info(f"  已生成 {i + 1}/{n_samples} 个音频文件")
    
    logger.info(f"已保存到: {output_dir}")
    
    return output_dir


def main():
    """主程序"""
    import argparse
    
    parser = argparse.ArgumentParser(description='生成示例数据用于系统测试')
    parser.add_argument('--n-samples', type=int, default=24, help='样本数量')
    parser.add_argument('--duration', type=float, default=2.0, help='音频时长（秒）')
    parser.add_argument('--output-dir', type=str, default='./data', help='数据输出目录')
    parser.add_argument('--audio-dir', type=str, default='./audio_samples', help='音频输出目录')
    parser.add_argument('--with-labels', action='store_true', default=True,
                       help='生成类别标签（默认：是，可跳过K-means聚类）')
    parser.add_argument('--no-labels', action='store_false', dest='with_labels',
                       help='不生成类别标签（需要K-means聚类）')
    
    args = parser.parse_args()
    
    logger.info("="*70)
    logger.info("生成示例数据")
    logger.info("="*70)
    
    # 生成数据
    comparison_file = generate_dummy_comparison_data(
        args.n_samples, args.output_dir, with_labels=args.with_labels
    )
    audio_dir = generate_dummy_audio_files(args.n_samples, args.duration, args.audio_dir)
    
    logger.info("\n" + "="*70)
    logger.info("数据生成完成！")
    logger.info("="*70)
    logger.info(f"\n使用以下命令运行系统：\n")
    logger.info(f"python main_pipeline.py \\")
    logger.info(f"  --audio-dir {audio_dir} \\")
    logger.info(f"  --comparison-file {comparison_file} \\")
    logger.info(f"  --sample-count {args.n_samples}")
    
    if args.with_labels:
        logger.info("\n💡 提示：数据包含预定义标签，可跳过K-means聚类")
        logger.info("   CSV包含 category_i 和 category_j 列（binaural/stereo）")


if __name__ == '__main__':
    main()
