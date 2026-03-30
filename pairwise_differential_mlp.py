"""
成对差分策略 MLP 训练器（Pairwise Differential Strategy）。

核心思想：
- 输入: Delta_X = X_binaural - X_stereo
- 输出: Delta_Y = Preference_binaural - Preference_stereo
- 全部 11 个主观维度统一执行差分建模
- 在 Pair 级别执行 LOOCV（每折留 1 对）
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNet,
    HuberRegressor,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.metrics import accuracy_score
from sklearn.model_selection import LeaveOneOut
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC, SVR

from perceptual_mlp import PerceptualMLP, PerceptualMLPTrainer

logger = logging.getLogger(__name__)


class PairwiseDifferentialMLPTrainer:
    """基于成对差分输入/标签的 Attention MLP 训练器。"""

    def __init__(
        self,
        verbose: bool = True,
        device: str = 'cpu',
        hidden_dim: int = 32,
        learning_rate: float = 0.001,
        max_epochs: int = 500,
        loss_type: str = 'huber',
        top_k_features: int = 8
    ):
        self.verbose = verbose
        self.device = device
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.loss_type = loss_type
        self.top_k_features = top_k_features
        self.feature_names: List[str] = []
        self.baseline_feature_selection_strategy = 'domain_knowledge'
        self.baseline_top_k = 8

    @staticmethod
    def _sign_consistency(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        计算符号一致率。

        规则：
        - sign(y_true) == sign(y_pred) 记为一致
        - 任意一侧为 0 视作一致（中性增量不惩罚）
        """
        sign_true = np.sign(y_true)
        sign_pred = np.sign(y_pred)
        consistent = (sign_true == sign_pred) | (sign_true == 0) | (sign_pred == 0)
        return float(np.mean(consistent))

    def _train_with_loocv(
        self,
        X_diff: np.ndarray,
        y_diff: np.ndarray,
        dim_name: str
    ) -> Dict:
        """对单个维度执行 Pair 级 LOOCV。"""
        loo = LeaveOneOut()
        predictions = []
        actuals = []
        attention_weights_list = []

        n_pairs, n_features = X_diff.shape
        logger.info(f"  {dim_name}: Pair-LOOCV, 训练样本={n_pairs - 1}, 测试样本=1")

        for train_idx, test_idx in loo.split(X_diff):
            X_train, X_test = X_diff[train_idx], X_diff[test_idx]
            y_train, y_test = y_diff[train_idx], y_diff[test_idx]

            selected_idx = self._select_top_k_features_fold(X_train, y_train, self.top_k_features)
            X_train = X_train[:, selected_idx]
            X_test = X_test[:, selected_idx]

            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            model = PerceptualMLP(
                input_dim=X_train.shape[1],
                hidden_dim=self.hidden_dim,
                dropout_rate=0.1,
                output_dim=1,
                output_mode='differential',
                output_range=(-100, 100)
            ).to(self.device)

            X_train_tensor = torch.FloatTensor(X_train_scaled).to(self.device)
            y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1).to(self.device)
            X_test_tensor = torch.FloatTensor(X_test_scaled).to(self.device)

            optimizer = optim.Adam(model.parameters(), lr=self.learning_rate)
            criterion = nn.HuberLoss(delta=1.0) if self.loss_type.lower() == 'huber' else nn.MSELoss()

            best_loss = float('inf')
            patience = 50
            patience_counter = 0

            model.train()
            for _ in range(self.max_epochs):
                optimizer.zero_grad()
                y_pred = model(X_train_tensor)
                loss = criterion(y_pred, y_train_tensor)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                if loss.item() < best_loss:
                    best_loss = loss.item()
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        break

            model.eval()
            with torch.no_grad():
                y_pred, attention_weights_by_dim = model(X_test_tensor, return_attention=True)
                y_pred_value = float(y_pred.cpu().numpy()[0, 0])
                attention_weights_list.append(attention_weights_by_dim[0])

            predictions.append(y_pred_value)
            actuals.append(float(y_test[0]))

        predictions = np.array(predictions, dtype=float)
        actuals = np.array(actuals, dtype=float)

        correlation = np.corrcoef(predictions, actuals)[0, 1]
        rmse = np.sqrt(np.mean((predictions - actuals) ** 2))
        mae = np.mean(np.abs(predictions - actuals))
        mse = np.mean((predictions - actuals) ** 2)
        sign_accuracy = self._sign_consistency(actuals, predictions)

        avg_attention_weights = None
        if attention_weights_list:
            avg_attention_weights = np.mean(np.array(attention_weights_list), axis=0)

        return {
            'predictions': predictions,
            'actuals': actuals,
            'r': float(correlation) if not np.isnan(correlation) else 0.0,
            'rmse': float(rmse),
            'mae': float(mae),
            'mse': float(mse),
            'sign_accuracy': float(sign_accuracy),
            'attention_weights': avg_attention_weights.tolist() if avg_attention_weights is not None else None
        }

    @staticmethod
    def _select_top_k_features_fold(X_train: np.ndarray, y_train: np.ndarray, top_k: int) -> np.ndarray:
        """在当前 LOOCV 训练折内基于相关性选择 Top-K 特征。"""
        n_features = X_train.shape[1]
        k = max(1, min(int(top_k), n_features))

        scores = np.zeros(n_features, dtype=float)
        for feat_idx in range(n_features):
            x_col = X_train[:, feat_idx]
            if np.std(x_col) <= 1e-8 or np.std(y_train) <= 1e-8:
                scores[feat_idx] = 0.0
                continue
            r = np.corrcoef(x_col, y_train)[0, 1]
            scores[feat_idx] = 0.0 if np.isnan(r) else abs(float(r))

        top_idx = np.argsort(scores)[-k:]
        return np.sort(top_idx)

    def _get_baseline_feature_names(self, n_features: int) -> List[str]:
        """返回用于公平基线对比的特征名列表。"""
        if self.feature_names and len(self.feature_names) == n_features:
            return list(self.feature_names)

        if self.feature_names:
            logger.warning(
                "feature_names 与输入特征维度不一致：%s vs %s，基线对比将退回为占位特征名",
                len(self.feature_names),
                n_features
            )

        return [f'feature_{feature_idx}' for feature_idx in range(n_features)]

    def _select_baseline_feature_indices(
        self,
        dimension_name: str,
        feature_names: List[str],
        X_train: np.ndarray,
        y_train: np.ndarray
    ) -> np.ndarray:
        """为传统基线选择与 MLP 一致的特征子集。"""
        strategy = (self.baseline_feature_selection_strategy or 'domain_knowledge').lower()

        if strategy == 'top_k':
            return PerceptualMLPTrainer._select_top_features_fold(
                X_train=X_train,
                Y_train=y_train.reshape(-1, 1),
                top_k=self.baseline_top_k
            )

        routing_helper = PerceptualMLPTrainer(input_dim=X_train.shape[1], verbose=False)
        selected_indices = routing_helper._filter_features_by_domain_knowledge(
            feature_names=feature_names,
            dimension_name=dimension_name
        )
        return np.asarray(selected_indices, dtype=int)

    @staticmethod
    def _build_baseline_estimators() -> Tuple[Dict[str, object], List[str], List[str]]:
        """构建传统机器学习基线（回归 + 分类）。"""
        regressors = {
            'LinearReg': LinearRegression(),
            'Ridge': Ridge(alpha=1.0),
            'Lasso': Lasso(alpha=0.01, max_iter=2000),
            'ElasticNet': ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=2000, random_state=42),
            'BayesianRidge': BayesianRidge(),
            'Huber': HuberRegressor(epsilon=1.35, alpha=0.0001, max_iter=200),
            'SVR': SVR(kernel='rbf', C=1.0),
            'KernelRidge': KernelRidge(alpha=1.0, kernel='rbf', gamma=None),
            'GPR': GaussianProcessRegressor(
                kernel=ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1e-4),
                alpha=1e-6,
                normalize_y=True,
                random_state=42
            ),
            'RF-Reg': RandomForestRegressor(n_estimators=50, max_depth=3, random_state=42),
            'ExtraTrees-Reg': ExtraTreesRegressor(n_estimators=80, max_depth=4, random_state=42),
            'GBDT-Reg': GradientBoostingRegressor(random_state=42),
            'AdaBoost-Reg': AdaBoostRegressor(n_estimators=100, random_state=42),
            'Dummy-Reg': DummyRegressor(strategy='mean'),
        }

        classifiers = {
            'LogReg': LogisticRegression(max_iter=1000, class_weight='balanced'),
            'LinearSVC': LinearSVC(C=1.0, class_weight='balanced', max_iter=2000, random_state=42),
            'SVC': SVC(kernel='rbf', C=1.0, class_weight='balanced'),
            'RF-Clf': RandomForestClassifier(n_estimators=50, max_depth=3, random_state=42),
            'ExtraTrees-Clf': ExtraTreesClassifier(n_estimators=80, max_depth=4, random_state=42),
            'GBDT-Clf': GradientBoostingClassifier(random_state=42),
            'AdaBoost-Clf': AdaBoostClassifier(n_estimators=100, random_state=42),
            'KNN': KNeighborsClassifier(n_neighbors=3),
            'GaussianNB': GaussianNB(),
            'MLP-Clf': MLPClassifier(
                hidden_layer_sizes=(16,),
                activation='relu',
                solver='adam',
                max_iter=1200,
                random_state=42
            ),
            'Calibrated-SVC': CalibratedClassifierCV(
                estimator=LinearSVC(C=1.0, class_weight='balanced', max_iter=2000, random_state=42),
                cv=3,
                method='sigmoid'
            ),
            'Dummy-Clf': DummyClassifier(strategy='most_frequent'),
        }

        estimators = {}
        estimators.update(regressors)
        estimators.update(classifiers)

        return estimators, list(regressors.keys()), list(classifiers.keys())

    @staticmethod
    def _safe_regression_fallback(y_train: np.ndarray) -> float:
        """回归基线异常时的保底预测。"""
        if y_train.size == 0:
            return 0.0
        return float(np.mean(y_train))

    @staticmethod
    def _safe_classification_fallback(y_train_class: np.ndarray) -> int:
        """分类基线异常时的保底预测（多数类）。"""
        if y_train_class.size == 0:
            return 0
        values, counts = np.unique(y_train_class, return_counts=True)
        return int(values[np.argmax(counts)])

    @staticmethod
    def _lookup_mlp_sign_accuracy(mlp_results_df: pd.DataFrame, dimension_name: str) -> float:
        """从传入的 MLP 结果表中提取单维度 Sign Accuracy。"""
        if 'dimension_name' in mlp_results_df.columns:
            matched_rows = mlp_results_df[mlp_results_df['dimension_name'] == dimension_name]
            if not matched_rows.empty:
                return float(matched_rows.iloc[0]['Sign_Accuracy'])

        if dimension_name in mlp_results_df.index and 'Sign_Accuracy' in mlp_results_df.columns:
            return float(mlp_results_df.loc[dimension_name, 'Sign_Accuracy'])

        raise KeyError(f"mlp_results_df 中缺少维度 '{dimension_name}' 的 Sign_Accuracy")

    def run_comprehensive_baseline_comparison(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        dimension_names: list,
        mlp_results_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        使用 LOOCV + 与 MLP 一致的特征路由，对传统回归器/分类器做公平对比。

        参数
        ------
        X : np.ndarray
            输入特征矩阵 (n_samples, n_features)
        Y : np.ndarray
            全部 11 个维度的连续标签 (n_samples, n_dims)
        dimension_names : list
            维度名称列表
        mlp_results_df : pd.DataFrame
            包含每个维度 Sign_Accuracy 的 MLP 结果表

        返回
        ------
        pd.DataFrame
            行为 11 个维度 + Average，列为各模型 Sign Accuracy
        """
        if X.ndim != 2:
            raise ValueError(f"X 必须是二维数组，当前形状: {X.shape}")
        if Y.ndim != 2:
            raise ValueError(f"Y 必须是二维数组，当前形状: {Y.shape}")
        if len(dimension_names) != Y.shape[1]:
            raise ValueError(
                f"dimension_names 长度与 Y 维度数不一致：{len(dimension_names)} vs {Y.shape[1]}"
            )
        if 'Sign_Accuracy' not in mlp_results_df.columns:
            raise KeyError("mlp_results_df 必须包含 'Sign_Accuracy' 列")

        logger.info("\n%s", '=' * 70)
        logger.info("Comprehensive Baseline Comparison (LOOCV + Fair Feature Routing)")
        logger.info("%s", '=' * 70)

        loo = LeaveOneOut()
        baseline_estimators, regressor_names, classifier_names = self._build_baseline_estimators()
        feature_names = self._get_baseline_feature_names(X.shape[1])
        comparison_rows = []

        for dim_idx, dim_name in enumerate(dimension_names):
            y_true = Y[:, dim_idx].astype(float)
            model_predictions = {model_name: [] for model_name in baseline_estimators}

            logger.info("基线对比维度: %s", dim_name)

            for train_idx, test_idx in loo.split(X):
                X_train = X[train_idx]
                X_test = X[test_idx]
                y_train = y_true[train_idx]

                selected_indices = self._select_baseline_feature_indices(
                    dimension_name=dim_name,
                    feature_names=feature_names,
                    X_train=X_train,
                    y_train=y_train
                )

                X_train_selected = X_train[:, selected_indices]
                X_test_selected = X_test[:, selected_indices]

                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train_selected)
                X_test_scaled = scaler.transform(X_test_selected)

                y_train_class = np.sign(y_train).astype(int)

                for model_name in regressor_names:
                    try:
                        estimator = clone(baseline_estimators[model_name])
                        estimator.fit(X_train_scaled, y_train)
                        y_pred = estimator.predict(X_test_scaled)
                        model_predictions[model_name].append(float(np.asarray(y_pred).ravel()[0]))
                    except Exception as reg_error:
                        logger.debug(
                            "Regressor %s 在维度 %s 某折失败，使用均值回退: %s",
                            model_name,
                            dim_name,
                            reg_error
                        )
                        model_predictions[model_name].append(self._safe_regression_fallback(y_train))

                for model_name in classifier_names:
                    if np.unique(y_train_class).size == 1:
                        model_predictions[model_name].append(int(y_train_class[0]))
                        continue

                    try:
                        estimator = clone(baseline_estimators[model_name])
                        estimator.fit(X_train_scaled, y_train_class)
                        y_pred_class = estimator.predict(X_test_scaled)
                        model_predictions[model_name].append(int(np.asarray(y_pred_class).ravel()[0]))
                    except Exception as clf_error:
                        logger.debug(
                            "Classifier %s 在维度 %s 某折失败，使用多数类回退: %s",
                            model_name,
                            dim_name,
                            clf_error
                        )
                        model_predictions[model_name].append(self._safe_classification_fallback(y_train_class))

            row = {
                'Dimension': dim_name,
                'MLP (Ours)': self._lookup_mlp_sign_accuracy(mlp_results_df, dim_name)
            }

            for model_name in regressor_names:
                row[model_name] = self._sign_consistency(
                    y_true,
                    np.asarray(model_predictions[model_name], dtype=float)
                )

            y_true_class = np.sign(y_true).astype(int)
            for model_name in classifier_names:
                row[model_name] = accuracy_score(
                    y_true_class,
                    np.asarray(model_predictions[model_name], dtype=int)
                )

            comparison_rows.append(row)

        comparison_df = pd.DataFrame(comparison_rows).set_index('Dimension')
        comparison_df.loc['Average'] = comparison_df.mean(axis=0)

        logger.info("\nComprehensive baseline comparison completed.")
        logger.info("平均 Sign Accuracy:\n%s", comparison_df.loc[['Average']].to_string())

        return comparison_df

    def train(
        self,
        X_diff: np.ndarray,
        Y_diff: np.ndarray,
        dimension_names: List[str]
    ) -> Dict:
        """训练全 11 维的增量预测模型。"""
        logger.info("\n" + "=" * 70)
        logger.info("成对差分策略 MLP 训练（Perceptual Gains）")
        logger.info("=" * 70)

        n_pairs, n_features = X_diff.shape
        n_dims = Y_diff.shape[1]
        logger.info(f"输入 Delta_X: {n_pairs} 对 × {n_features} 特征")
        logger.info(f"目标 Delta_Y: {n_pairs} 对 × {n_dims} 维度")

        differential_results = {}
        predictions_matrix = np.zeros_like(Y_diff, dtype=float)
        actuals_matrix = np.zeros_like(Y_diff, dtype=float)
        correlations = np.zeros(n_dims, dtype=float)
        rmse_values = np.zeros(n_dims, dtype=float)
        sign_accuracies = np.zeros(n_dims, dtype=float)

        for dim_idx, dim_name in enumerate(dimension_names):
            logger.info(f"\n训练维度: {dim_name}")
            y_dim = Y_diff[:, dim_idx]
            result = self._train_with_loocv(X_diff, y_dim, dim_name)
            differential_results[dim_name] = result

            predictions_matrix[:, dim_idx] = result['predictions']
            actuals_matrix[:, dim_idx] = result['actuals']
            correlations[dim_idx] = result['r']
            rmse_values[dim_idx] = result['rmse']
            sign_accuracies[dim_idx] = result['sign_accuracy']

            logger.info(
                f"  r={result['r']:.4f}, RMSE={result['rmse']:.4f}, Sign={result['sign_accuracy']:.4f}"
            )

        summary = {
            'strategy': 'pairwise_differential',
            'mean_r': float(np.mean(correlations)),
            'mean_rmse': float(np.mean(rmse_values)),
            'mean_sign_accuracy': float(np.mean(sign_accuracies)),
            'n_dimensions': int(n_dims),
            'n_pairs': int(n_pairs)
        }

        logger.info("\n" + "=" * 70)
        logger.info("性能摘要（Perceptual Gains）")
        logger.info("=" * 70)
        logger.info(f"平均 r: {summary['mean_r']:.4f}")
        logger.info(f"平均 RMSE: {summary['mean_rmse']:.4f}")
        logger.info(f"平均符号一致率: {summary['mean_sign_accuracy']:.4f}")

        return {
            'differential_results': differential_results,
            'summary': summary,
            'predictions': predictions_matrix,
            'actual': actuals_matrix,
            'correlations': correlations,
            'rmse': rmse_values,
            'sign_accuracy': sign_accuracies,
            'dimension_names': dimension_names,
            'strategy_type': 'pairwise_differential',
            'n_pairs': n_pairs,
            'n_features': n_features
        }

    def save_results(self, results: Dict, output_dir: str) -> None:
        """保存差分策略结果到 JSON 文件。"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        json_results = {
            'differential_results': {
                k: {
                    kk: float(vv) if isinstance(vv, (np.ndarray, np.floating)) else vv
                    for kk, vv in v.items()
                    if kk not in ('predictions', 'actuals')
                }
                for k, v in results['differential_results'].items()
            },
            'summary': results['summary'],
            'strategy_type': results.get('strategy_type', 'pairwise_differential'),
            'n_pairs': results.get('n_pairs'),
            'n_features': results.get('n_features')
        }

        output_file = output_path / 'pairwise_differential_results.json'
        with open(output_file, 'w') as f:
            json.dump(json_results, f, indent=2, ensure_ascii=False)

        logger.info(f"✓ 成对差分结果已保存到 {output_file}")
