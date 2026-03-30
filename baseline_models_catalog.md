# Baseline Models Catalog

This file lists all baseline models currently included in the comprehensive comparison in pairwise_differential_mlp.py.

## Total

- Total baseline models: 26
- Regressors: 14
- Classifiers: 12

## Regressor Baselines

1. LinearReg (LinearRegression)
2. Ridge (Ridge)
3. Lasso (Lasso)
4. ElasticNet (ElasticNet)
5. BayesianRidge (BayesianRidge)
6. Huber (HuberRegressor)
7. SVR (SVR)
8. KernelRidge (KernelRidge)
9. GPR (GaussianProcessRegressor)
10. RF-Reg (RandomForestRegressor)
11. ExtraTrees-Reg (ExtraTreesRegressor)
12. GBDT-Reg (GradientBoostingRegressor)
13. AdaBoost-Reg (AdaBoostRegressor)
14. Dummy-Reg (DummyRegressor)

## Classifier Baselines

1. LogReg (LogisticRegression)
2. LinearSVC (LinearSVC)
3. SVC (SVC)
4. RF-Clf (RandomForestClassifier)
5. ExtraTrees-Clf (ExtraTreesClassifier)
6. GBDT-Clf (GradientBoostingClassifier)
7. AdaBoost-Clf (AdaBoostClassifier)
8. KNN (KNeighborsClassifier)
9. GaussianNB (GaussianNB)
10. MLP-Clf (MLPClassifier)
11. Calibrated-SVC (CalibratedClassifierCV with LinearSVC)
12. Dummy-Clf (DummyClassifier)

## Notes

- Evaluation protocol: LOOCV with the same feature routing strategy used by the MLP pipeline.
- Regressor models are evaluated by Sign Accuracy through sign consistency.
- Classifier models are evaluated by Sign Accuracy through class label accuracy on sign targets.
