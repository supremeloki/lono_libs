/**
 * The twenty columns and the seven schemes, generated from docs/arena/engine.py.
 * tests/arena/test_spec_parity.py fails if this file drifts from the Python.
 */
export const METRICS = [
  {
    "key": "Accuracy",
    "label": "Accuracy",
    "section": 1,
    "source": "notebook",
    "target": 0.98,
    "formula": "mean(y_pred == y_true), exact match",
    "applies": "both"
  },
  {
    "key": "Correlation",
    "label": "Correlation",
    "section": 2,
    "source": "notebook",
    "target": 0.98,
    "formula": "np.corrcoef(y_true, y_pred)[0, 1]",
    "applies": "both"
  },
  {
    "key": "MAE",
    "label": "MAE",
    "section": 3,
    "source": "notebook",
    "target": 0.01,
    "formula": "mean|y_true - y_pred|",
    "applies": "both"
  },
  {
    "key": "MSE",
    "label": "MSE",
    "section": 4,
    "source": "notebook",
    "target": 0.01,
    "formula": "mean((y_true - y_pred)^2)",
    "applies": "both"
  },
  {
    "key": "R2",
    "label": "R²",
    "section": 5,
    "source": "notebook",
    "target": 1.0,
    "formula": "1 - SS_res / SS_tot",
    "applies": "both"
  },
  {
    "key": "Skewness",
    "label": "Skewness",
    "section": 6,
    "source": "notebook",
    "target": 0.0,
    "formula": "skew(y_pred - y_true)",
    "applies": "both"
  },
  {
    "key": "Kurtosis",
    "label": "Kurtosis",
    "section": 7,
    "source": "notebook",
    "target": 3.0,
    "formula": "kurtosis(y_pred - y_true), excess",
    "applies": "both"
  },
  {
    "key": "ROC_AUC",
    "label": "ROC-AUC",
    "section": 8,
    "source": "notebook",
    "target": 0.98,
    "formula": "roc_auc_score(y_true, predict_proba)",
    "applies": "classification"
  },
  {
    "key": "Precision",
    "label": "Precision",
    "section": 9,
    "source": "notebook",
    "target": 1.0,
    "formula": "precision_score(..., average='weighted') · binary on a thresholded target",
    "applies": "both"
  },
  {
    "key": "Recall",
    "label": "Recall",
    "section": 10,
    "source": "notebook",
    "target": 1.0,
    "formula": "recall_score(..., average='weighted') · binary on a thresholded target",
    "applies": "both"
  },
  {
    "key": "F1",
    "label": "F1",
    "section": 11,
    "source": "notebook",
    "target": 1.0,
    "formula": "f1_score(..., average='weighted') · binary on a thresholded target",
    "applies": "both"
  },
  {
    "key": "Kappa",
    "label": "Kappa",
    "section": 12,
    "source": "notebook",
    "target": 1.0,
    "formula": "cohen_kappa_score(y_true, y_pred)",
    "applies": "both"
  },
  {
    "key": "BalAcc",
    "label": "Bal. acc.",
    "section": 13,
    "source": "notebook",
    "target": 1.0,
    "formula": "balanced_accuracy_score(y_true, y_pred)",
    "applies": "both"
  },
  {
    "key": "MCC",
    "label": "MCC",
    "section": 14,
    "source": "notebook",
    "target": 1.0,
    "formula": "matthews_corrcoef(y_true, y_pred)",
    "applies": "both"
  },
  {
    "key": "LogLoss",
    "label": "Log loss",
    "section": 15,
    "source": "notebook",
    "target": 0.0,
    "formula": "log_loss(y_true, sigmoid(y_pred))",
    "applies": "both"
  },
  {
    "key": "CMAcc",
    "label": "CM acc.",
    "section": 16,
    "source": "notebook",
    "target": 1.0,
    "formula": "(TP + TN) / total",
    "applies": "classification"
  },
  {
    "key": "RMSE",
    "label": "RMSE",
    "section": null,
    "source": "added",
    "target": 0.01,
    "formula": "sqrt(MSE)",
    "applies": "both"
  },
  {
    "key": "MedAE",
    "label": "MedAE",
    "section": null,
    "source": "added",
    "target": 0.01,
    "formula": "median|y_true - y_pred|",
    "applies": "both"
  },
  {
    "key": "ExplVar",
    "label": "Expl. var.",
    "section": null,
    "source": "added",
    "target": 1.0,
    "formula": "1 - Var(residual) / Var(y_true)",
    "applies": "both"
  },
  {
    "key": "Specificity",
    "label": "Specificity",
    "section": null,
    "source": "added",
    "target": 1.0,
    "formula": "TN / (TN + FP)",
    "applies": "classification"
  }
];

export const SCHEMES = {
  "Balanced": {
    "Accuracy": 0.2,
    "Correlation": 0.2,
    "MAE": 0.15,
    "MSE": 0.15,
    "R2": 0.2,
    "Skewness": 0.05,
    "Kurtosis": 0.05
  },
  "Accuracy_Focus": {
    "Accuracy": 0.4,
    "Correlation": 0.1,
    "MAE": 0.1,
    "MSE": 0.1,
    "R2": 0.2,
    "Skewness": 0.05,
    "Kurtosis": 0.05
  },
  "Error_Focus": {
    "Accuracy": 0.1,
    "Correlation": 0.1,
    "MAE": 0.3,
    "MSE": 0.3,
    "R2": 0.1,
    "Skewness": 0.05,
    "Kurtosis": 0.05
  },
  "Distribution_Focus": {
    "Accuracy": 0.1,
    "Correlation": 0.1,
    "MAE": 0.1,
    "MSE": 0.1,
    "R2": 0.2,
    "Skewness": 0.2,
    "Kurtosis": 0.2
  },
  "Correlation_Focus": {
    "Accuracy": 0.1,
    "Correlation": 0.4,
    "MAE": 0.1,
    "MSE": 0.1,
    "R2": 0.2,
    "Skewness": 0.05,
    "Kurtosis": 0.05
  },
  "R2_Focus": {
    "Accuracy": 0.1,
    "Correlation": 0.1,
    "MAE": 0.1,
    "MSE": 0.1,
    "R2": 0.4,
    "Skewness": 0.1,
    "Kurtosis": 0.1
  },
  "Error_Distribution": {
    "Accuracy": 0.1,
    "Correlation": 0.1,
    "MAE": 0.2,
    "MSE": 0.2,
    "R2": 0.1,
    "Skewness": 0.15,
    "Kurtosis": 0.15
  }
};

export const COMBINE_KEYS = ["Accuracy", "Correlation", "MAE", "MSE", "R2", "Skewness", "Kurtosis"];
