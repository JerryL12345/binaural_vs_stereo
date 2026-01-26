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
    用于感知特征映射的单隐藏层神经网络。
    
    架构:
    - 输入层: n_objective_features (+ 可选分类特征)
    - 隐藏层: hidden_dim=16, ReLU 激活
    - Dropout: 0.1
    - 输出层: 12 个主观维度 (每个感知维度一个)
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
        hidden_dim: int = 16,
        dropout_rate: float = 0.1,
        output_dim: int = 12
    ):
        """
        初始化 MLP。
        
        参数:
        -----------
        input_dim : int
            输入特征数量
        hidden_dim : int
            隐藏单元数量 (默认: 16)
        dropout_rate : float
            丢弃率 (默认: 0.1)
        output_dim : int
            输出维度数量 (默认: 12 个感知维度)
        """
        super(PerceptualMLP, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # 网络架构
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播。
        
        参数:
        -----------
        x : torch.Tensor (batch_size, input_dim)
            输入特征
            
        返回:
        --------
        out : torch.Tensor (batch_size, output_dim)
            预测的感知分值
        """
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class PerceptualMLPTrainer:
    """
    使用留一法交叉验证的感知 MLP 训练器。
    
    参数:
    -----------
    input_dim : int
        客观特征数量
    hidden_dim : int
        隐藏单元数量 (默认: 16)
    learning_rate : float
        优化器学习率 (默认: 0.001)
    batch_size : int
        训练期间的批大小 (默认: 4)
    max_epochs : int
        最大训练周期 (默认: 500)
    device : str
        'cpu' 或 'cuda'
    verbose : bool
        打印训练日志
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 16,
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
        
        logger.info(f"开始 LOOCV，样本数: {n_samples}...")
        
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
            
            # 获取预测
            with torch.no_grad():
                model.eval()
                X_test_dev = X_test_t.to(self.device)
                pred_scaled = model(X_test_dev).cpu().numpy()
                pred = self.scaler_Y.inverse_transform(pred_scaled)
            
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
        }
        
        if self.verbose:
            logger.info(f"\nLOOCV 完成:")
            logger.info(f"  平均相关系数: {results['mean_correlation']:.4f}")
            logger.info(f"  平均 RMSE: {results['mean_rmse']:.4f}")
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
