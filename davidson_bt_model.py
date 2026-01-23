"""
Davidson-BT 扩展模型用于带平局的配对比较
使用 PyTorch 实现极大似然估计

论文参考: Davidson & Beaver (1977) - 扩展 Bradley-Terry 模型
数学模型: P(i > j) = exp(β_i) / [exp(β_i) + exp(β_j) + α√(exp(β_i)exp(β_j))]
"""

import numpy as np
import torch
import torch.optim as optim
from torch.nn import Parameter
import logging
from typing import Tuple

logger = logging.getLogger(__name__)


class DavidsonBTExtended:
    """
    使用 MLE 的 Davidson-BT 模型，支持平局处理。
    
    参数:
    -----------
    n_items : int
        要比较的项目数量
    learning_rate : float
        优化器学习率
    max_iterations : int
        最大优化迭代次数
    device : str
        'cpu' 或 'cuda'
    verbose : bool
        是否打印训练进度
    """
    
    def __init__(
        self,
        n_items: int,
        learning_rate: float = 0.01,
        max_iterations: int = 1000,
        device: str = 'cpu',
        verbose: bool = True
    ):
        self.n_items = n_items
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.device = torch.device(device)
        self.verbose = verbose
        
        # Initialize parameters
        self.beta = Parameter(torch.zeros(n_items, device=self.device))
        self.alpha = Parameter(torch.tensor(0.5, device=self.device))  # Tie parameter
        
    def fit(
        self,
        win_matrix: np.ndarray,
        lose_matrix: np.ndarray,
        tie_matrix: np.ndarray,
        convergence_tol: float = 1e-5
    ) -> Tuple[np.ndarray, float]:
        """
        使用 MLE 拟合模型。
        
        参数:
        -----------
        win_matrix : np.ndarray (n_items, n_items)
            w_ij = 项目 i 战胜项目 j 的次数
        lose_matrix : np.ndarray (n_items, n_items)
            l_ij = 项目 i 负于项目 j 的次数
        tie_matrix : np.ndarray (n_items, n_items)
            t_ij = 项目 i 与项目 j 平局的次数
            
        返回:
        --------
        beta_scores : np.ndarray
            标准化感知分值 (0-100)
        alpha : float
            平局阈值参数
        """
        # 转换为张量
        W = torch.tensor(win_matrix, dtype=torch.float32, device=self.device)
        L = torch.tensor(lose_matrix, dtype=torch.float32, device=self.device)
        T = torch.tensor(tie_matrix, dtype=torch.float32, device=self.device)
        
        # 初始化优化器
        optimizer = optim.Adam([self.beta, self.alpha], lr=self.learning_rate)
        
        best_loss = float('inf')
        patience = 50
        patience_counter = 0
        
        for iteration in range(self.max_iterations):
            optimizer.zero_grad()
            
            # 计算对数似然
            loss = self._negative_log_likelihood(W, L, T)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            # Alpha 约束: 保持在 [0, 1] 以确保稳定性
            with torch.no_grad():
                self.alpha.clamp_(min=0.001, max=0.999)
            
            current_loss = loss.item()
            
            if self.verbose and (iteration + 1) % 100 == 0:
                logger.info(f"迭代 {iteration + 1}: 损失 = {current_loss:.6f}, "
                          f"α = {self.alpha.item():.4f}")
            
            # 早停
            if current_loss < best_loss - convergence_tol:
                best_loss = current_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter > patience:
                    if self.verbose:
                        logger.info(f"在迭代 {iteration + 1} 处收敛")
                    break
        
        # 提取和标准化结果
        beta_np = self.beta.detach().cpu().numpy()
        alpha_np = self.alpha.item()
        
        # 标准化到 0-100 范围
        beta_min = beta_np.min()
        beta_max = beta_np.max()
        beta_normalized = 100 * (beta_np - beta_min) / (beta_max - beta_min + 1e-8)
        
        if self.verbose:
            logger.info(f"模型拟合完成。β 范围: [{beta_normalized.min():.2f}, "
                       f"{beta_normalized.max():.2f}], α = {alpha_np:.4f}")
        
        return beta_normalized, alpha_np
    
    def _negative_log_likelihood(
        self,
        W: torch.Tensor,
        L: torch.Tensor,
        T: torch.Tensor
    ) -> torch.Tensor:
        """
        计算扩展 BT 模型的负对数似然。
        
        似然: P(i>j)^w_ij * P(tie_ij)^t_ij * P(i<j)^l_ij
        
        其中:
        P(i > j) = exp(β_i) / [exp(β_i) + exp(β_j) + α√(exp(β_i)exp(β_j))]
        P(tie) = α√(exp(β_i)exp(β_j)) / [exp(β_i) + exp(β_j) + α√(exp(β_i)exp(β_j))]
        """
        # 计算所有对的分母
        exp_beta = torch.exp(self.beta)  # 形状: (n_items,)
        
        # 配对比较的广播
        exp_beta_i = exp_beta.unsqueeze(1)  # (n_items, 1)
        exp_beta_j = exp_beta.unsqueeze(0)  # (1, n_items)
        
        # 几何平均项
        sqrt_product = torch.sqrt(exp_beta_i * exp_beta_j)  # (n_items, n_items)
        
        # 分母: β_i + β_j + α√(β_i β_j)
        denom = exp_beta_i + exp_beta_j + self.alpha * sqrt_product + 1e-8
        
        # 概率
        P_i_win = exp_beta_i / denom  # (n_items, n_items)
        P_tie = self.alpha * sqrt_product / denom  # (n_items, n_items)
        P_j_win = exp_beta_j / denom  # (n_items, n_items)
        
        # 夹紧以避免 log(0)
        P_i_win = torch.clamp(P_i_win, min=1e-8)
        P_tie = torch.clamp(P_tie, min=1e-8)
        P_j_win = torch.clamp(P_j_win, min=1e-8)
        
        # 对数似然
        log_likelihood = (
            torch.sum(W * torch.log(P_i_win)) +
            torch.sum(T * torch.log(P_tie)) +
            torch.sum(L * torch.log(P_j_win))
        )
        
        return -log_likelihood
    
    def predict_probabilities(self, item_i: int, item_j: int) -> Tuple[float, float, float]:
        """
        预测两个项目之间的比较概率。
        
        返回:
        --------
        p_i_wins : float
            项目 i 赢的概率
        p_tie : float
            平局的概率
        p_j_wins : float
            项目 j 赢的概率
        """
        with torch.no_grad():
            exp_beta = torch.exp(self.beta)
            exp_i = exp_beta[item_i].item()
            exp_j = exp_beta[item_j].item()
            
            sqrt_product = np.sqrt(exp_i * exp_j)
            denom = exp_i + exp_j + self.alpha.item() * sqrt_product
            
            p_i_wins = exp_i / denom
            p_tie = self.alpha.item() * sqrt_product / denom
            p_j_wins = exp_j / denom
            
            return p_i_wins, p_tie, p_j_wins
