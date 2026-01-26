"""
留一法交叉验证感知 MLP 回归
将客观音频特征映射到主观感知维度的神经网络。

12 个主观感知维度:
- 1.1 明亮度：中、高音是否充分、饱满而且不刺耳
- 1.2 厚重感：低频是否充足、强劲，听感有力度，但又不会轰头、模糊
- 1.3 清晰度：所有声音元素细节是否清晰
- 1.4 频谱均衡：高中低频比例是否合适，有无过分突出某个频段

- 2.1 定位精准：水平/垂直方向定位是否清晰，能否听清各声音元素的位置
- 2.2 移动声源定位连续性：声源运动过程位置是否清晰可辨，听感上是否不自然
- 2.3 声源宽度：声音元素在左右方向上的展开情况
- 2.4 声源深度：声源在前后方向上是否有延展性，而不是单一平面

- 3.1 沉浸感：是否感觉被声音包围或环绕，感知处于声场之中
- 3.2 声音外化感：声音定位不局限于头内，而是处于头外
- 3.3 混响声质量：混响是否自然，无噪声/失真/梳状滤波/强度不均等问题
- 3.4 混响声能量：混响能量多少，充足但不过分为最佳
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
from sklearn.cluster import KMeans
import logging
from typing import Tuple, Dict, List, Optional
from tqdm import tqdm

logger = logging.getLogger(__name__)


class PerceptualMLP(nn.Module):
    """
    基于特征注意力机制的感知 MLP 神经网络。
    
    架构（Attention MLP）:
    - 输入层: n_objective_features (+ 可选分类特征)
    - 特征注意力模块: 自动学习特征重要性权重
    - 编码器: 128 → 64 → 32 (逐步降维 + BatchNorm + Dropout)
    - 输出层: 12 个主观维度 (每个感知维度一个)
    
    优势:
    - 避免信息瓶颈：60+ 维逐步压缩，保留关键信息
    - 特征选择：注意力机制自动学习哪些特征对预测重要
    - 防过拟合：BatchNorm + 渐进式 Dropout (0.3 → 0.2 → 0.1)
    - 可解释性：可提取注意力权重分析特征重要性
    """
    
    # Subjective perceptual dimensions (12 dims)
    PERCEPTUAL_DIMS = {
        # Timbral Quality (音质) - 4 dims
        'brightness': 0,  # 1.1 明亮度
        'fullness_thickness': 1,  # 1.2 厚重感
        'clarity': 2,  # 1.3 清晰度
        'spectral_balance': 3,  # 1.4 频谱均衡
        # Localization (定位) - 4 dims
        'localization_precision': 4,  # 2.1 定位精准度
        'movement_continuity': 5,  # 2.2 移动连续性
        'source_width': 6,  # 2.3 声源宽度/ASW
        'source_depth': 7,  # 2.4 声源深度
        # Spatial Impression (空间感) - 4 dims
        'envelopment_immersion': 8,  # 3.1 包围感/沉浸感
        'externalization': 9,  # 3.2 声音外化感
        'reverberation_quality': 10,  # 3.3 混响质量
        'reverberation_energy': 11  # 3.4 混响能量
    }
    
    PERCEPTUAL_DIM_NAMES = [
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
        "Reverberation Energy"
    ]
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,  # 默认改为 64（注意力后的主干维度）
        dropout_rate: float = 0.1,
        output_dim: int = 12
    ):
        """
        初始化 Attention MLP。
        
        参数:
        -----------
        input_dim : int
            输入特征数量（60+ 维 + 可选类别特征）
        hidden_dim : int
            主干网络隐藏维度（默认: 64，注意力模块会保持 input_dim）
        dropout_rate : float
            基础丢弃率（默认: 0.1，编码器会使用递减策略）
        output_dim : int
            输出维度数量（默认: 12 个感知维度）
        """
        super(PerceptualMLP, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # ========== 特征注意力模块 ==========
        # 学习每个特征的重要性权重
        self.feature_attention = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.LayerNorm(input_dim),  # 稳定训练
            nn.Sigmoid()  # 输出 [0,1] 权重
        )
        
        # ========== 输入归一化 ==========
        self.input_bn = nn.BatchNorm1d(input_dim)
        
        # ========== 编码器：逐步降维 ==========
        # 128 维：初步提取高层特征
        self.encoder_layer1 = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3)  # 较高 dropout，防止过拟合
        )
        
        # 64 维：中层特征压缩
        self.encoder_layer2 = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2)  # 中等 dropout
        )
        
        # 32 维：最终特征表示
        self.encoder_layer3 = nn.Sequential(
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout_rate)  # 最低 dropout (0.1)
        )
        
        # ========== 输出层 ==========
        self.output_layer = nn.Linear(32, output_dim)
        
        # 用于存储最后一次前向传播的注意力权重（可用于可视化）
        self.last_attention_weights = None
        
    def forward(self, x: torch.Tensor, return_attention: bool = False) -> torch.Tensor:
        """
        前向传播。
        
        参数:
        -----------
        x : torch.Tensor (batch_size, input_dim)
            输入特征
        return_attention : bool
            是否返回注意力权重（用于可视化分析）
            
        返回:
        --------
        out : torch.Tensor (batch_size, output_dim)
            预测的感知分值
        或 (out, attention_weights) 如果 return_attention=True
        """
        # 输入归一化（处理单样本情况）
        if x.size(0) > 1:
            x_norm = self.input_bn(x)
        else:
            # 单样本时跳过 BatchNorm
            x_norm = x
        
        # 计算特征注意力权重
        attention_weights = self.feature_attention(x_norm)
        self.last_attention_weights = attention_weights.detach()  # 存储用于分析
        
        # 应用注意力加权
        x_weighted = x_norm * attention_weights
        
        # 逐层编码（单样本时 BatchNorm 自动切换到 eval 模式）
        h1 = self.encoder_layer1(x_weighted)
        h2 = self.encoder_layer2(h1)
        h3 = self.encoder_layer3(h2)
        
        # 输出预测
        out = self.output_layer(h3)
        
        if return_attention:
            return out, attention_weights
        return out
    
    def get_feature_importance(self, X: torch.Tensor) -> np.ndarray:
        """
        获取特征重要性（平均注意力权重）。
        
        参数:
        -----------
        X : torch.Tensor (n_samples, input_dim)
            输入特征张量
            
        返回:
        --------
        importance : np.ndarray (input_dim,)
            每个特征的平均重要性分数
        """
        self.eval()
        with torch.no_grad():
            _, attention_weights = self.forward(X, return_attention=True)
            importance = attention_weights.mean(dim=0).cpu().numpy()
        return importance


class PerceptualMLPTrainer:
    """
    使用留一法交叉验证的感知 MLP 训练器（Attention MLP 版本）。
    
    特点：
    - 特征注意力机制：自动学习特征重要性
    - 深层架构：128→64→32 逐步降维，避免信息瓶颈
    - 防过拟合：BatchNorm + 渐进式 Dropout
    - 可解释性：可提取注意力权重分析
    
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
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,  # 从 16 改为 64
        learning_rate: float = 0.001,
        batch_size: int = 4,
        max_epochs: int = 500,
        device: str = 'cpu',
        verbose: bool = True
    ):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.device = torch.device(device)
        self.verbose = verbose
        
        self.scaler_X = StandardScaler()
        self.scaler_Y = StandardScaler()
        
    def _train_single_epoch(
        self,
        model: PerceptualMLP,
        train_loader: DataLoader,
        optimizer: optim.Optimizer,
        criterion: nn.MSELoss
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
        如果没有提供类别标签，使用 KMeans 自动生成。
        
        参数
        -----
        X : np.ndarray
            特征矩阵 (n_samples, n_features)
        categories : Optional[np.ndarray]
            类别标签 (n_samples,)，如果为 None 则自动生成
        
        返回
        -----
        categories : np.ndarray
            类别标签
        was_inferred : bool
            是否是推断的（True）还是提供的（False）
        """
        if categories is not None:
            return categories, False
        
        # 使用 KMeans 自动聚类
        logger.info("未提供类别标签，使用 KMeans (n_clusters=3) 进行自动聚类...")
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        categories = kmeans.fit_predict(X)
        logger.info(f"自动聚类完成：{np.bincount(categories)} (簇数: 3)")
        
        return categories, True
    
    def _append_category_features(self, X: np.ndarray, categories: np.ndarray) -> np.ndarray:
        """
        将类别标签作为 One-hot 编码特征拼接到特征矩阵。
        
        参数
        -----
        X : np.ndarray
            原始特征矩阵 (n_samples, n_features)
        categories : np.ndarray
            类别标签 (n_samples,)
        
        返回
        -----
        X_with_cat : np.ndarray
            拼接类别特征后的矩阵 (n_samples, n_features + n_classes)
        """
        n_classes = len(np.unique(categories))
        one_hot = np.zeros((len(categories), n_classes))
        one_hot[np.arange(len(categories)), categories] = 1
        
        X_with_cat = np.concatenate([X, one_hot], axis=1)
        
        logger.info(f"类别特征已拼接：{X.shape} + {one_hot.shape} = {X_with_cat.shape}")
        
        return X_with_cat
    
    def train_loocv(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        dimension_names: List[str] = None,
        categories: Optional[np.ndarray] = None
    ) -> Dict:
        """
        使用留一法交叉验证进行训练。
        
        参数
        -----
        X : np.ndarray (n_samples, n_features)
            客观特征
        Y : np.ndarray (n_samples, n_dimensions)
            主观 BT 分值 (11 或 12 维度)
        dimension_names : list
            输出维度的名称
        categories : Optional[np.ndarray]
            类别标签 (n_samples,)。如果提供，将作为 One-hot 特征拼接；
            如果为 None，将使用 KMeans 自动聚类生成
            
        返回
        -------
        results : dict
            LOOCV 结果包括预测、相关性、RMSE、类别信息
        """
        # 处理类别标签
        categories_used, categories_inferred = self._infer_categories_if_missing(X, categories)
        
        # 如果使用了类别，拼接 One-hot 编码特征
        if categories_used is not None:
            X_original = X.copy()
            X = self._append_category_features(X, categories_used)
            input_dim = X.shape[1]
            
            # 更新 trainer 的 input_dim
            self.input_dim = input_dim
        
        n_samples = X.shape[0]
        n_dims = Y.shape[1]
        
        if dimension_names is None:
            dimension_names = PerceptualMLP.PERCEPTUAL_DIM_NAMES
        
        # 结果存储
        all_predictions = np.zeros_like(Y)
        all_correlations = []
        all_rmse = []
        all_attention_weights = []  # 存储所有样本的注意力权重
        
        logger.info(f"开始 LOOCV（Attention MLP），样本数: {n_samples}，特征维度: {X.shape[1]}...")
        
        for test_idx in tqdm(range(n_samples), desc="LOOCV 进度", disable=not self.verbose):
            # 创建训练/测试分割
            train_mask = np.ones(n_samples, dtype=bool)
            train_mask[test_idx] = False
            
            X_train = X[train_mask]
            Y_train = Y[train_mask]
            X_test = X[test_idx:test_idx+1]
            Y_test = Y[test_idx:test_idx+1]
            
            # 在训练数据上拟合缩放器
            X_train_scaled = self.scaler_X.fit_transform(X_train)
            Y_train_scaled = self.scaler_Y.fit_transform(Y_train)
            
            X_test_scaled = self.scaler_X.transform(X_test)
            
            # 转换为张量
            X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
            Y_train_t = torch.tensor(Y_train_scaled, dtype=torch.float32)
            X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
            Y_test_t = torch.tensor(self.scaler_Y.transform(Y_test), dtype=torch.float32)
            
            # 创建数据加载器
            train_dataset = TensorDataset(X_train_t, Y_train_t)
            train_loader = DataLoader(
                train_dataset,
                batch_size=min(self.batch_size, len(train_dataset)),
                shuffle=True
            )
            
            # 为此折叠创建新模型
            model = PerceptualMLP(
                input_dim=X.shape[1],
                hidden_dim=self.hidden_dim,
                output_dim=n_dims
            ).to(self.device)
            
            optimizer = optim.Adam(model.parameters(), lr=self.learning_rate)
            criterion = nn.MSELoss()
            
            # 训练
            best_val_loss = float('inf')
            patience_counter = 0
            patience = 50
            
            for epoch in range(self.max_epochs):
                train_loss = self._train_single_epoch(model, train_loader, optimizer, criterion)
                
                # 在测试集上评估
                with torch.no_grad():
                    model.eval()
                    X_test_dev = X_test_t.to(self.device)
                    Y_test_dev = Y_test_t.to(self.device)
                    pred_scaled = model(X_test_dev)
                    val_loss = criterion(pred_scaled, Y_test_dev).item()
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        break
            
            # 获取预测和注意力权重
            with torch.no_grad():
                model.eval()
                X_test_dev = X_test_t.to(self.device)
                pred_scaled, attention_weights = model(X_test_dev, return_attention=True)
                pred_scaled = pred_scaled.cpu().numpy()
                pred = self.scaler_Y.inverse_transform(pred_scaled)
                
                # 收集注意力权重
                attention_weights_np = attention_weights.cpu().numpy()[0]  # (input_dim,)
                all_attention_weights.append(attention_weights_np)
            
            all_predictions[test_idx] = pred[0]
        
        # 计算相关系数和 RMSE
        for dim_idx in range(n_dims):
            corr, _ = pearsonr(Y[:, dim_idx], all_predictions[:, dim_idx])
            rmse = np.sqrt(mean_squared_error(Y[:, dim_idx], all_predictions[:, dim_idx]))
            
            all_correlations.append(corr)
            all_rmse.append(rmse)
            
            if self.verbose:
                logger.info(f"维度 {dim_idx+1} ({dimension_names[dim_idx]}): "
                           f"r={corr:.4f}, RMSE={rmse:.4f}")
        
        # 计算平均注意力权重（特征重要性）
        attention_weights_matrix = np.array(all_attention_weights)  # (n_samples, input_dim)
        feature_importance = attention_weights_matrix.mean(axis=0)  # (input_dim,)
        
        results = {
            'predictions': all_predictions,
            'actual': Y,
            'correlations': np.array(all_correlations),
            'rmse': np.array(all_rmse),
            'mean_correlation': np.mean(all_correlations),
            'mean_rmse': np.mean(all_rmse),
            'dimension_names': dimension_names,
            'categories_used': categories_used,
            'categories_inferred': categories_inferred,
            'attention_weights': attention_weights_matrix,  # (n_samples, input_dim)
            'feature_importance': feature_importance,  # (input_dim,) 平均重要性
        }
        
        if self.verbose:
            logger.info(f"\nLOOCV 完成 (Attention MLP):")
            logger.info(f"  平均相关系数: {results['mean_correlation']:.4f}")
            logger.info(f"  平均 RMSE: {results['mean_rmse']:.4f}")
            logger.info(f"  特征重要性: 已计算（{len(feature_importance)} 个特征）")
            if categories_inferred:
                logger.info(f"  类别标签：自动推断 (KMeans)")
            else:
                logger.info(f"  类别标签：用户提供")
        
        return results
    
    def train_single_dimension(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        dimension_idx: int,
        dimension_name: str = None
    ) -> Dict:
        """
        为单个感知维度训练独立模型。
        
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
            
        返回:
        --------
        results : dict
            单维度 LOOCV 结果
        """
        if dimension_name is None:
            dimension_name = PerceptualMLP.PERCEPTUAL_DIM_NAMES[dimension_idx]
        
        # 提取单个维度
        Y_single = Y[:, dimension_idx:dimension_idx+1]
        
        logger.info(f"\n为维度训练模型: {dimension_name}")
        
        # 使用 output_dim=1 重新训练
        trainer_single = PerceptualMLPTrainer(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            learning_rate=self.learning_rate,
            batch_size=self.batch_size,
            max_epochs=self.max_epochs,
            device=str(self.device),
            verbose=self.verbose
        )
        
        results = trainer_single.train_loocv(X, Y_single, [dimension_name])
        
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