"""
空间音频系统的配置模块
"""

import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, Any

@dataclass
class AudioConfig:
    """音频处理配置。"""
    sample_rate: int = 44100
    window_duration: float = 1.0  # 秒
    overlap: float = 0.0  # 比例
    max_delay_iacc: float = 1.0  # 毫秒

@dataclass
class BayesianConfig:
    """Davidson-BT 模型配置。"""
    learning_rate: float = 0.01
    max_iterations: int = 1000
    convergence_tol: float = 1e-5
    alpha_min: float = 0.001
    alpha_max: float = 0.999

@dataclass
class MLPConfig:
    """MLP 网络配置。"""
    hidden_dim: int = 16
    dropout_rate: float = 0.1
    learning_rate: float = 0.001
    batch_size: int = 4
    max_epochs: int = 500
    early_stopping_patience: int = 50

@dataclass
class SystemConfig:
    """完整系统配置。"""
    audio: AudioConfig = None
    bayesian: BayesianConfig = None
    mlp: MLPConfig = None
    device: str = 'cpu'
    output_dir: str = './results'
    
    def __post_init__(self):
        if self.audio is None:
            self.audio = AudioConfig()
        if self.bayesian is None:
            self.bayesian = BayesianConfig()
        if self.mlp is None:
            self.mlp = MLPConfig()
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典。"""
        return {
            'audio': asdict(self.audio),
            'bayesian': asdict(self.bayesian),
            'mlp': asdict(self.mlp),
            'device': self.device,
            'output_dir': self.output_dir
        }
    
    def save(self, filepath: str) -> None:
        """将配置保存到 JSON 文件。"""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, filepath: str) -> 'SystemConfig':
        """从 JSON 文件加载配置。"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        return cls(
            audio=AudioConfig(**data.get('audio', {})),
            bayesian=BayesianConfig(**data.get('bayesian', {})),
            mlp=MLPConfig(**data.get('mlp', {})),
            device=data.get('device', 'cpu'),
            output_dir=data.get('output_dir', './results')
        )

# 默认配置
DEFAULT_CONFIG = SystemConfig()
