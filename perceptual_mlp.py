"""
留一法交叉验证感知 MLP 回归（维度级别独立注意力机制）
将客观音频特征映射到主观感知维度的神经网络。

11 个主观感知维度（带独立注意力）:
- 1.1 明亮度：中、高音是否充分、饱满而且不刺耳
- 1.2 厚重感：低频是否充足、强劲，听感有力度，但又不会轰头、模糊
- 1.3 清晰度：所有声音元素细节是否清晰
- 1.4 频谱均衡：高中低频比例是否合适，有无过分突出某个频段

- 2.1 定位精准：水平/垂直方向定位是否清晰，能否听清各声音元素的位置
- 2.2 声源宽度：声音元素在左右方向上的展开情况
- 2.3 声源深度：声源在前后方向上是否有延展性，而不是单一平面

- 3.1 沉浸感：是否感觉被声音包围或环绕，感知处于声场之中
- 3.2 声音外化感：声音定位不局限于头内，而是处于头外
- 3.3 混响声质量：混响是否自然，无噪声/失真/梳状滤波/强度不均等问题
- 3.4 混响声能量：混响能量多少，充足但不过分为最佳

【V3.2.0 更新】维度级别的独立注意力机制：
每个主观维度都有自己独立的注意力权重，用于学习该维度最重要的63个客观特征。
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
import logging
from typing import Tuple, Dict, List, Optional
from tqdm import tqdm

logger = logging.getLogger(__name__)


class PerceptualMLP(nn.Module):
    """
    基于维度级别特征注意力机制的感知 MLP 神经网络（V3.2.0）。
    
    架构（Dimension-wise Attention MLP）:
    - 输入层: 63个客观特征维度
    - 维度级注意力模块: 每个主观维度都有自己独立的注意力权重
      * 为每个主观维度学习它对63个客观特征的权重分布
      * 共计11×63=693个独立学习的注意力权重
    - 共享编码器: 浅层 16 维（所有维度共享）
    - 输出层: 11 个主观维度（每个维度独立输出）
    
    优势:
    - 维度特异性：每个主观维度的注意力机制独立训练，捕捉维度特有的特征依赖
    - 可解释性：可直接提取每个维度的特征重要性排序（63维排序×11个维度）
    - 特征选择：自动学习哪些客观特征对哪个主观维度最重要
    - 参数高效：注意力权重共693个，远小于完全独立模型
    """
    
    # Subjective perceptual dimensions (11 dims - removed Movement Continuity)
    PERCEPTUAL_DIMS = {
        # Timbral Quality (音质) - 4 dims
        'brightness': 0,  # 1.1 明亮度
        'fullness_thickness': 1,  # 1.2 厚重感
        'clarity': 2,  # 1.3 清晰度
        'spectral_balance': 3,  # 1.4 频谱均衡
        # Localization (定位) - 3 dims
        'localization_precision': 4,  # 2.1 定位精准度
        'source_width': 5,  # 2.2 声源宽度/ASW
        'source_depth': 6,  # 2.3 声源深度
        # Spatial Impression (空间感) - 4 dims
        'envelopment_immersion': 7,  # 3.1 包围感/沉浸感
        'externalization': 8,  # 3.2 声音外化感
        'reverberation_quality': 9,  # 3.3 混响质量
        'reverberation_energy': 10  # 3.4 混响能量
    }
    
    PERCEPTUAL_DIM_NAMES = [
        "Brightness",
        "Fullness/Thickness",
        "Clarity",
        "Spectral Balance",
        "Localization Precision",
        "Source Width",
        "Source Depth",
        "Envelopment/Immersion",
        "Externalization",
        "Reverberation Quality",
        "Reverberation Energy"
    ]
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 16,
        dropout_rate: float = 0.1,
        output_dim: int = 11,  # 11个主观维度
        output_mode: str = 'absolute',  # 'absolute' 或 'differential'
        output_range: tuple = (0, 100)  # 输出值范围
    ):
        """
        初始化 Dimension-wise Attention MLP。
        
        参数:
        -----------
        input_dim : int
            输入特征数量（63维客观特征）
        hidden_dim : int
            共享编码器的隐藏维度（默认: 64）
        dropout_rate : float
            基础丢弃率（默认: 0.1）
        output_dim : int
            输出维度数量（默认: 11 个感知维度）
        output_mode : str
            输出模式：'absolute'(绝对预测) 或 'differential'(差分预测)
        output_range : tuple
            输出值范围（absolute模式下有效）
        """
        super(PerceptualMLP, self).__init__()
        
        self.input_dim = input_dim
        # 论文约束：共享编码器固定为 16 维。
        self.hidden_dim = 16
        self.output_dim = output_dim
        self.output_mode = output_mode
        self.output_range = output_range
        
        # ========== 维度级别的独立特征注意力模块 ==========
        # 为每个主观维度创建独立的注意力机制
        # 每个维度学习一个长度为 input_dim 的权重向量
        self.dimension_attention = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, input_dim),
                nn.LayerNorm(input_dim),
                nn.Sigmoid()  # 输出 [0,1] 权重
            )
            for _ in range(output_dim)
        ])
        
        # 存储所有维度的注意力权重（用于可视化和分析）
        self.last_attention_weights = None  # (output_dim, input_dim)
        
        # ========== 输入归一化 ==========
        self.input_bn = nn.BatchNorm1d(input_dim)
        
        # ========== 共享编码器：极简浅层，抑制小样本高维过拟合 ==========
        self.encoder_layer = nn.Sequential(
            nn.Linear(input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5)
        )

        # ========== 输出层 ==========
        self.output_layer = nn.Linear(self.hidden_dim, output_dim)
        
    def forward(self, x: torch.Tensor, return_attention: bool = False):
        """
        前向传播（维度级注意力机制）。
        
        参数:
        -----------
        x : torch.Tensor (batch_size, input_dim)
            输入特征（63维客观特征）
        return_attention : bool
            是否返回注意力权重（用于可视化分析）
            
        返回:
        --------
        out : torch.Tensor (batch_size, output_dim)
            预测的感知分值
        或 (out, attention_weights_dict) 如果 return_attention=True
          attention_weights_dict: {
              'weights': np.ndarray (output_dim, input_dim),  # 每个维度的注意力权重
              'tensor': torch.Tensor (batch_size*output_dim, input_dim)  # 计算过程中的权重
          }
        """
        batch_size = x.size(0)
        
        # 输入归一化（处理单样本情况）
        if batch_size > 1:
            x_norm = self.input_bn(x)
        else:
            # 单样本时跳过 BatchNorm
            x_norm = x
        
        # ========== 维度级别的注意力加权 ==========
        # 为每个维度应用不同的注意力权重
        x_weighted_list = []
        attention_weights_list = []
        
        for dim_idx in range(self.output_dim):
            # 计算第 dim_idx 个维度的注意力权重
            attention_w = self.dimension_attention[dim_idx](x_norm)  # (batch_size, input_dim)
            
            # 应用注意力加权
            x_weighted = x_norm * attention_w  # (batch_size, input_dim)
            x_weighted_list.append(x_weighted)
            attention_weights_list.append(attention_w.detach())
        
        # 堆叠所有加权后的特征
        # x_weighted_all: (batch_size*output_dim, input_dim)
        x_weighted_all = torch.cat(x_weighted_list, dim=0)
        
        # 存储注意力权重供后续分析
        attention_weights_tensor = torch.cat(attention_weights_list, dim=0)  # (batch_size*output_dim, input_dim)
        self.last_attention_weights = attention_weights_tensor.detach()
        
        # ========== 共享编码器 ==========
        h = self.encoder_layer(x_weighted_all)

        # ========== 输出层 ==========
        out_all = self.output_layer(h)  # (batch_size*output_dim, output_dim)
        
        # 重新整形输出为 (batch_size, output_dim)
        # out_all 的形状是 (batch_size*output_dim, output_dim)
        # 我们需要将其变为 (batch_size, output_dim)
        # 方法：对角线元素提取或按维度顺序重排
        out_list = []
        for dim_idx in range(self.output_dim):
            # 取第 dim_idx 个维度对应的批次的第 dim_idx 个输出
            start_idx = dim_idx * batch_size
            end_idx = (dim_idx + 1) * batch_size
            out_list.append(out_all[start_idx:end_idx, dim_idx])  # (batch_size,)
        
        out = torch.stack(out_list, dim=1)  # (batch_size, output_dim)
        
        # 【关键修复4】输出范围限制
        if self.output_mode == 'absolute':
            # 绝对建模：使用 Sigmoid 映射到 [0, 1]，再缩放到 [min, max]
            out_min, out_max = self.output_range
            out = torch.sigmoid(out) * (out_max - out_min) + out_min
        elif self.output_mode == 'differential':
            # 差分建模：使用 Tanh 映射到 [-1, 1]，契合三分制净胜率标签
            out = torch.tanh(out)
        # 否则不做限制（原始输出）
        
        if return_attention:
            # 提取每个维度的平均注意力权重
            attention_weights_np = attention_weights_tensor.mean(dim=0).cpu().numpy()  # (input_dim,)
            
            # 或者返回完整的维度级权重
            attention_weights_by_dim = []
            for dim_idx in range(self.output_dim):
                start_idx = dim_idx * batch_size
                end_idx = (dim_idx + 1) * batch_size
                dim_weights = attention_weights_tensor[start_idx:end_idx].mean(dim=0).cpu().numpy()
                attention_weights_by_dim.append(dim_weights)
            attention_weights_by_dim = np.array(attention_weights_by_dim)  # (output_dim, input_dim)
            
            return out, attention_weights_by_dim
        return out
    
    def get_feature_importance_by_dimension(self, X: torch.Tensor) -> Dict[str, np.ndarray]:
        """
        获取每个主观维度的特征重要性排序。
        
        参数:
        -----------
        X : torch.Tensor (n_samples, input_dim)
            输入特征张量
            
        返回:
        --------
        importance_dict : dict
            {
                'dim_0_Brightness': np.ndarray (input_dim,),  # 第0维的特征重要性
                'dim_1_FullnessThickness': np.ndarray (input_dim,),
                ...
                'dim_10_ReverbEnergy': np.ndarray (input_dim,),
                'avg_importance': np.ndarray (input_dim,)  # 平均重要性
            }
        """
        self.eval()
        with torch.no_grad():
            _, attention_weights_by_dim = self.forward(X, return_attention=True)
            # attention_weights_by_dim: (output_dim, input_dim)
            
            importance_dict = {}
            for dim_idx in range(self.output_dim):
                dim_name = self.PERCEPTUAL_DIM_NAMES[dim_idx].replace('/', '')
                key = f"dim_{dim_idx}_{dim_name}"
                importance_dict[key] = attention_weights_by_dim[dim_idx]
            
            # 添加平均重要性
            importance_dict['avg_importance'] = attention_weights_by_dim.mean(axis=0)
            
        return importance_dict


class PerceptualMLPTrainer:
    """
    使用留一法交叉验证的感知 MLP 训练器（Attention MLP 版本）。
    
    【V4.0 更新】领域知识硬编码特征路由：
    - 放弃自动特征选择（因为 N<<P 导致伪相关）
    - 为每个感知维度硬编码物理规律指导的特征子集
    - 每个维度独立训练极简模型
    
    特点：
    - 领域知识路由：基于声学物理的特征分组
    - 维度独立训练：每个主观维度有自己的特征组合
    - 极简架构：避免在小数据集上过拟合
    - 可解释性：特征选择基于物理原理而非数据驱动
    
    参数:
    -----------
    input_dim : int
        客观特征数量（60+ 维）
    hidden_dim : int
        主干隐藏维度（默认: 64）
    learning_rate : float
        优化器学习率（默认: 0.001）
    batch_size : int
        训练批大小（默认: 4）
    max_epochs : int
        最大训练周期（默认: 500）
    device : str
        'cpu' 或 'cuda'
    verbose : bool
        打印训练日志
    """
    
    # 【V4.0】领域知识硬编码特征路由字典
    # 将 11 个感知维度映射到物理特征关键词（基于特征名的子串匹配）
    DOMAIN_KNOWLEDGE_ROUTING = {
        # 1. 音色/频域维度 (基于频谱和能量特征)
        "Brightness": ["spectral_centroid", "spectral_rolloff", "high_freq", "energy"],
        "Fullness/Thickness": ["low_freq", "rms", "spectral_flatness", "lfcc"],
        "Clarity": ["spectral_centroid", "spectral_flatness", "transient", "iacc_early"],
        "Spectral Balance": ["spectral_centroid", "spectral_rolloff", "spectral_flatness"],
        
        # 2. 空间/定位维度 (基于双耳差异、侧边能量和去相关特征)
        "Localization Precision": ["ild", "itd", "iacc_early", "msc"],
        "Source Width": ["iacc_avg", "iacc_max", "side_rms", "diffuseness", "ild"],
        "Source Depth": ["iacc_avg", "diffuseness", "msc", "itd"],
        
        # 3. 沉浸感与混响维度 (基于整体空间感和混响特征)
        "Envelopment/Immersion": ["iacc_avg", "iacc_max", "side_rms", "diffuseness", "energy"],
        "Externalization": ["iacc_avg", "ild", "itd", "msc"],
        "Reverberation Quality": ["iacc_avg", "diffuseness", "spectral_flatness", "side_rms"],
        "Reverberation Energy": ["side_rms", "diffuseness", "rms", "energy"]
    }
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,  # 从 16 改为 64
        learning_rate: float = 0.001,
        batch_size: int = 4,
        max_epochs: int = 500,
        weight_decay: float = 1e-2,
        max_grad_norm: float = 1.0,
        val_split: float = 0.1,
        loss_type: str = "huber",
        lr_patience: int = 15,
        lr_factor: float = 0.5,
        min_lr: float = 1e-5,
        seed: int = 42,
        output_mode: str = 'absolute',
        output_range: tuple = (0, 100),
        device: str = 'cpu',
        verbose: bool = True,
        loocv_top_k: int = 8
    ):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm
        self.val_split = val_split
        self.loss_type = loss_type
        self.lr_patience = lr_patience
        self.lr_factor = lr_factor
        self.min_lr = min_lr
        self.seed = seed
        self.output_mode = output_mode
        self.output_range = output_range
        self.device = torch.device(device)
        self.verbose = verbose
        self.loocv_top_k = loocv_top_k
        
        self.scaler_X = StandardScaler()
        self.scaler_Y = StandardScaler()
        
    def _filter_features_by_domain_knowledge(
        self,
        feature_names: list,
        dimension_name: str
    ) -> list:
        """
        【V4.0】根据领域知识字典，返回匹配到的特征索引列表。
        
        参数:
        ------
        feature_names : list
            所有特征名称列表
        dimension_name : str
            感知维度名称（如 "Brightness"）
            
        返回:
        ------
        selected_indices : list
            匹配到的特征索引列表
        """
        if dimension_name not in self.DOMAIN_KNOWLEDGE_ROUTING:
            logger.warning(
                f"维度 '{dimension_name}' 不在领域知识路由中，返回全部特征"
            )
            return list(range(len(feature_names)))
        
        keywords = self.DOMAIN_KNOWLEDGE_ROUTING[dimension_name]
        selected_indices = []
        
        for idx, name in enumerate(feature_names):
            name_lower = name.lower()
            # 如果特征名包含任意关键词，则选择该特征
            if any(keyword in name_lower for keyword in keywords):
                selected_indices.append(idx)
        
        # 如果没匹配到任何特征，fallback 到前 5 个特征避免报错
        if not selected_indices:
            logger.warning(
                f"维度 '{dimension_name}' 未匹配到特征（关键词: {keywords}），"
                f"fallback 使用前 5 个特征"
            )
            selected_indices = list(range(min(5, len(feature_names))))
        
        logger.info(
            f"维度 '{dimension_name}': 从 {len(feature_names)} 个特征中"
            f"选择了 {len(selected_indices)} 个特征 (关键词: {keywords})"
        )
        
        return selected_indices
    
    @staticmethod
    def _select_top_features_fold(
        X_train: np.ndarray,
        Y_train: np.ndarray,
        top_k: int
    ) -> np.ndarray:
        """
        【可选 Top-K 策略】基于训练折的特征相关性选择 Top-K 个特征。
        
        仅在 strategy='top_k' 模式下使用。
        """
        n_features = X_train.shape[1]
        k = max(1, min(top_k, n_features))

        feature_scores = np.zeros(n_features, dtype=float)
        for feat_idx in range(n_features):
            x_col = X_train[:, feat_idx]
            if np.std(x_col) <= 1e-8:
                continue

            corrs = []
            for dim_idx in range(Y_train.shape[1]):
                y_col = Y_train[:, dim_idx]
                if np.std(y_col) <= 1e-8:
                    continue
                r = np.corrcoef(x_col, y_col)[0, 1]
                if not np.isnan(r):
                    corrs.append(abs(float(r)))

            feature_scores[feat_idx] = np.mean(corrs) if corrs else 0.0

        top_indices = np.argsort(feature_scores)[-k:]
        return np.sort(top_indices)
        
    def _train_single_epoch(
        self,
        model: PerceptualMLP,
        train_loader: DataLoader,
        optimizer: optim.Optimizer,
        criterion  # 【修复4】改为通用类型，支持Huber
    ) -> float:
        """训练一个周期。"""
        model.train()
        total_loss = 0.0
        
        for X_batch, Y_batch in train_loader:
            X_batch = X_batch.to(self.device)
            Y_batch = Y_batch.to(self.device)
            
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, Y_batch)
            loss.backward()
            if self.max_grad_norm is not None and self.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def _evaluate(
        self,
        model: PerceptualMLP,
        X: torch.Tensor,
        Y: torch.Tensor
    ) -> Tuple[np.ndarray, float]:
        """在数据上评估模型。"""
        model.eval()
        with torch.no_grad():
            X = X.to(self.device)
            Y = Y.to(self.device)
            pred = model(X).cpu().numpy()
            Y_np = Y.cpu().numpy()
            
            mse = np.mean((pred - Y_np) ** 2)
            rmse = np.sqrt(mse)
        
        return pred, rmse
    
    def _infer_categories_if_missing(self, X: np.ndarray, categories: Optional[np.ndarray] = None) -> Tuple[np.ndarray, bool]:
        """
        """
        return categories

    @staticmethod
    def _compute_sign_consistency(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        计算符号一致率（Sign_Consistency）。

        规则：
        - sign(y_true) == sign(y_pred) 记为一致
        - 任意一侧为 0 视作一致（中性增量不惩罚）
        """
        sign_true = np.sign(y_true)
        sign_pred = np.sign(y_pred)
        consistent = (sign_true == sign_pred) | (sign_true == 0) | (sign_pred == 0)
        return float(np.mean(consistent))

    def train_loocv(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        dimension_names: List[str] = None,
        categories: Optional[np.ndarray] = None,
        feature_selection_strategy: str = 'domain_knowledge',
        top_k: int = 8
    ) -> Dict:
        """
        【V4.0+】支持策略切换的 LOOCV 训练。
        
        使用留一法交叉验证进行训练。
        
        参数
        -----
        X : np.ndarray (n_samples, n_features)
            客观特征（原始未标准化）
        Y : np.ndarray (n_samples, n_dimensions)
            主观 BT 分值 (11维度)
        dimension_names : list
            输出维度的名称
        categories : Optional[np.ndarray]
            类别标签 (n_samples,)
        feature_selection_strategy : str
            特征选择策略 ('domain_knowledge' 或 'top_k')
            - 'domain_knowledge': 【V4.0】使用领域知识硬编码特征路由
            - 'top_k': 基于数据相关性的动态 Top-K 选择
        top_k : int
            Top-K 策略下选择的特征数（默认: 8）
            
        返回
        -------
        results : dict
            LOOCV 结果包括预测、相关性、RMSE
        """
        n_samples = X.shape[0]
        n_dims = Y.shape[1]
        
        if dimension_names is None:
            dimension_names = PerceptualMLP.PERCEPTUAL_DIM_NAMES
        
        # 获取特征名称用于特征选择
        feature_names = getattr(self, '_feature_names', None)
        
        # 结果存储
        all_predictions = np.zeros_like(Y)
        all_correlations = []
        all_rmse = []
        all_sign_accuracy = []
        all_attention_weights = []
        fold_selected_indices = []
        
        strategy_name = {
            'domain_knowledge': '【V4.0】领域知识特征路由',
            'top_k': '【动态 Top-K】基于相关性'
        }.get(feature_selection_strategy, '未知策略')
        
        logger.info(
            f"{strategy_name} LOOCV，样本数: {n_samples}，特征维度: {X.shape[1]}，"
            f"特征选择策略: {feature_selection_strategy}"
        )
        
        # 确定特征选择方法
        if feature_selection_strategy == 'domain_knowledge':
            # 【V4.0】确定当前维度名称（假设传入单维度或取第一个维度作为主维度）
            current_dimension = dimension_names[0] if dimension_names else None
            
            # 【V4.0】使用领域知识选择特征（对所有折都相同，因为是基于维度名称而非数据相关性）
            if current_dimension and feature_names:
                domain_feature_indices = self._filter_features_by_domain_knowledge(feature_names, current_dimension)
                logger.info(
                    f"维度 '{current_dimension}' 应用领域知识特征选择：{len(domain_feature_indices)} 个特征"
                )
            else:
                domain_feature_indices = list(range(X.shape[1]))
                logger.warning("未能应用领域知识，使用全部特征")
            
            use_fixed_features = True
        
        elif feature_selection_strategy == 'top_k':
            logger.info(f"【Top-K 策略】将在每个 LOOCV 折使用相关性基础的 Top-{top_k} 选择")
            use_fixed_features = False
        else:
            raise ValueError(f"未知的特征选择策略: {feature_selection_strategy}")
        
        for test_idx in tqdm(range(n_samples), desc="LOOCV 进度", disable=not self.verbose):
            # 固定随机种子以提升稳定性
            fold_seed = self.seed + test_idx
            np.random.seed(fold_seed)
            torch.manual_seed(fold_seed)

            # 创建训练/测试分割
            train_mask = np.ones(n_samples, dtype=bool)
            train_mask[test_idx] = False
            
            X_train = X[train_mask]
            Y_train = Y[train_mask]
            X_test = X[test_idx:test_idx+1]

            # 【策略切换】应用特征选择
            if feature_selection_strategy == 'domain_knowledge':
                selected_feature_indices = domain_feature_indices
            else:  # top_k
                selected_feature_indices = self._select_top_features_fold(
                    X_train,
                    Y_train,
                    top_k=top_k
                )
            
            X_train = X_train[:, selected_feature_indices]
            X_test = X_test[:, selected_feature_indices]
            
            fold_selected_indices.append(np.array(selected_feature_indices))

            # 【关键修复5】仅在训练集上fit StandardScaler
            scaler_X = StandardScaler()
            scaler_Y = StandardScaler()
            
            X_train_scaled = scaler_X.fit_transform(X_train)  # fit on train only
            Y_train_scaled = scaler_Y.fit_transform(Y_train)  # fit on train only
            
            # 使用训练集的scaler transform测试集
            X_test_scaled = scaler_X.transform(X_test)
            # Y不用transform（测试时不需要标准化标签）
            
            # 转换为张量（简化版：不再拆分验证集）
            X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
            Y_train_t = torch.tensor(Y_train_scaled, dtype=torch.float32)
            X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
            
            # 创建数据加载器
            train_dataset = TensorDataset(X_train_t, Y_train_t)
            train_loader = DataLoader(
                train_dataset,
                batch_size=min(self.batch_size, len(train_dataset)),
                shuffle=True
            )
            
            # 为此折叠创建新模型
            model = PerceptualMLP(
                input_dim=X_train.shape[1],
                hidden_dim=self.hidden_dim,
                output_dim=n_dims,
                output_mode=self.output_mode,
                output_range=self.output_range
            ).to(self.device)
            
            optimizer = optim.Adam(
                model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )
            
            # 【关键修复4】使用Huber Loss
            if self.loss_type.lower() == "huber":
                criterion = nn.HuberLoss(delta=1.0)
            else:
                criterion = nn.MSELoss()
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=self.lr_factor,
                patience=self.lr_patience,
                min_lr=self.min_lr
            )
            
            # 训练（简化版：无验证集）
            for epoch in range(self.max_epochs):
                train_loss = self._train_single_epoch(model, train_loader, optimizer, criterion)
                
                # 简单早停：基于训练损失
                if epoch > 50 and train_loss < 0.001:
                    break
            
            # 获取预测（无需逆标准化，因为输出有范围限制）
            with torch.no_grad():
                model.eval()
                X_test_dev = X_test_t.to(self.device)
                pred, attention_weights_by_dim = model(X_test_dev, return_attention=True)
                pred = pred.cpu().numpy()
                
                # 收集维度级注意力权重并映射回原始特征空间
                full_attention = np.zeros((n_dims, X.shape[1]), dtype=float)
                full_attention[:, selected_feature_indices] = attention_weights_by_dim
                all_attention_weights.append(full_attention)
            
            all_predictions[test_idx] = pred[0]
        
        # 计算相关系数和 RMSE
        for dim_idx in range(n_dims):
            corr, _ = pearsonr(Y[:, dim_idx], all_predictions[:, dim_idx])
            rmse = np.sqrt(mean_squared_error(Y[:, dim_idx], all_predictions[:, dim_idx]))
            sign_acc = self._compute_sign_consistency(Y[:, dim_idx], all_predictions[:, dim_idx])
            
            all_correlations.append(corr)
            all_rmse.append(rmse)
            all_sign_accuracy.append(sign_acc)
            
            if self.verbose:
                logger.info(f"维度 {dim_idx+1} ({dimension_names[dim_idx]}): "
                           f"r={corr:.4f}, RMSE={rmse:.4f}, Sign={sign_acc:.4f}")
        
        # ========== 维度级别的特征重要性计算 ==========
        # all_attention_weights: list of (output_dim, input_dim) arrays
        # 堆叠为 (n_samples, output_dim, input_dim)
        attention_weights_tensor = np.array(all_attention_weights)  # (n_samples, output_dim, input_dim)
        
        # 计算每个维度的平均特征重要性
        dimension_feature_importance = attention_weights_tensor.mean(axis=0)  # (output_dim, input_dim)
        
        # 计算全局平均重要性（所有维度的平均）
        global_feature_importance = dimension_feature_importance.mean(axis=0)  # (input_dim,)
        
        results = {
            'predictions': all_predictions,
            'actual': Y,
            'correlations': np.array(all_correlations),
            'rmse': np.array(all_rmse),
            'sign_accuracy': np.array(all_sign_accuracy),
            'mean_correlation': np.mean(all_correlations),
            'mean_rmse': np.mean(all_rmse),
            'mean_sign_accuracy': np.mean(all_sign_accuracy),
            'dimension_names': dimension_names,
            'attention_weights': attention_weights_tensor,  # (n_samples, output_dim, input_dim) 【维度级】
            'dimension_feature_importance': dimension_feature_importance,  # (output_dim, input_dim)【新增】
            'feature_importance': global_feature_importance,  # (input_dim,) 全局平均重要性
            'fold_selected_indices': [idx.tolist() for idx in fold_selected_indices],
        }
        
        if self.verbose:
            logger.info(f"\nLOOCV 完成 (Dimension-wise Attention MLP V3.2.0):")
            logger.info(f"  平均相关系数: {results['mean_correlation']:.4f}")
            logger.info(f"  平均 RMSE: {results['mean_rmse']:.4f}")
            logger.info(f"  平均符号一致率: {results['mean_sign_accuracy']:.4f}")
            logger.info(f"  维度级特征重要性: ({n_dims} 维度 × {X.shape[1]} 特征)")
            logger.info(f"  全局特征重要性: {len(global_feature_importance)} 个特征")
        
        return results
    
    def train_single_dimension(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        dimension_idx: int,
        dimension_name: str = None,
        feature_names: List[str] = None,
        feature_selection_strategy: str = 'domain_knowledge',
        top_k: int = 8
    ) -> Dict:
        """
        【V4.0+】为单个感知维度训练独立模型，支持策略切换。
        
        参数:
        -----------
        X : np.ndarray
            客观特征
        Y : np.ndarray
            所有主观维度
        dimension_idx : int
            要训练的维度索引
        dimension_name : str
            维度名称
        feature_names : List[str]
            特征名称列表，用于领域知识路由
        feature_selection_strategy : str
            特征选择策略 ('domain_knowledge' 或 'top_k')
        top_k : int
            Top-K 策略下的特征数
            
        返回:
        --------
        results : dict
            单维度 LOOCV 结果
        """
        if dimension_name is None:
            dimension_name = PerceptualMLP.PERCEPTUAL_DIM_NAMES[dimension_idx]
        
        # 提取单个维度
        Y_single = Y[:, dimension_idx:dimension_idx+1]
        
        strategy_display = {
            'domain_knowledge': '领域知识特征路由',
            'top_k': f'Top-{top_k} 相关性选择'
        }.get(feature_selection_strategy, '未知策略')
        
        logger.info(f"\n为维度 '{dimension_name}' 训练模型（{strategy_display}）")
        
        # 使用 output_dim=1 重新训练
        trainer_single = PerceptualMLPTrainer(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            learning_rate=self.learning_rate,
            batch_size=self.batch_size,
            max_epochs=self.max_epochs,
            output_mode=self.output_mode,
            output_range=self.output_range,
            device=str(self.device),
            verbose=self.verbose
        )
        
        # 传递特征名称供领域知识路由使用
        if feature_names is not None:
            trainer_single._feature_names = feature_names
        
        results = trainer_single.train_loocv(
            X, Y_single, [dimension_name],
            feature_selection_strategy=feature_selection_strategy,
            top_k=top_k
        )
        
        return results    
    @staticmethod
    def plot_feature_importance(
        feature_importance: np.ndarray,
        feature_names: List[str],
        top_k: int = 20,
        save_path: str = None
    ):
        """
        可视化特征重要性（注意力权重）。
        
        参数:
        -----------
        feature_importance : np.ndarray
            特征重要性分数 (input_dim,)
        feature_names : List[str]
            特征名称列表
        top_k : int
            显示前 k 个最重要的特征（默认: 20）
        save_path : str
            保存路径（如果为 None 则显示）
        """
        import matplotlib.pyplot as plt
        
        # 排序并选择 top_k
        sorted_indices = np.argsort(feature_importance)[::-1][:top_k]
        top_importance = feature_importance[sorted_indices]
        top_names = [feature_names[i] for i in sorted_indices]
        
        # 绘图
        plt.figure(figsize=(10, 8))
        plt.barh(range(top_k), top_importance, color='steelblue')
        plt.yticks(range(top_k), top_names, fontsize=9)
        plt.xlabel('Attention Weight (Feature Importance)', fontsize=12)
        plt.title(f'Top {top_k} Most Important Features', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"特征重要性图已保存: {save_path}")
        else:
            plt.show()
        plt.close()