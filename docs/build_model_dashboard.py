"""Build the LONO arena from the notebook's own section pipeline.

The notebook is organised as seventeen numbered sections.  Every section is the
same table with the same four numbers::

    Model | Type | Training Score | Testing Score | Difference

and one rule for the winner::

    best = argmin |Testing Score - target|

where ``target`` is a per-section constant (0.98 for Accuracy, 0.01 for MAE,
1.0 for R2, 3.0 for Kurtosis, ...).  Section 17 then combines seven of those
metrics under seven weighting schemes.

This builder reproduces that table shape: for every model and every metric it
stores the training score, the testing score, their difference and the distance
from the section's target.  Nothing on the page is typed by hand.

Twenty metric columns, twenty sections of provenance:

* sections 1-16 are the notebook's own single-metric sections;
* RMSE, MedAE, explained variance and specificity are additions (labelled);
* the score column is section 17, the seven-scheme weighted combination.

Run from the repository root::

    python docs/extract_notebook_snapshot.py
    python docs/build_model_dashboard.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "docs" / "model_dashboard_template.html"
OUTPUT = ROOT / "docs" / "model-dashboard.html"
SNAPSHOT = ROOT / "docs" / "notebook_snapshot.json"
PLACEHOLDER = "__LONO_DATA__"
SEED = 42

SHORT = {
    "LogisticRegression": "Logistic",
    "RandomForestClassifier": "RandForest",
    "GradientBoostingClassifier": "GradBoost",
    "XGBoostClassifier": "XGBoost",
    "LightGBMClassifier": "LightGBM",
    "CatBoostClassifier": "CatBoost",
    "SVC": "SVC",
    "DecisionTreeClassifier": "DecTree",
    "KNeighborsClassifier": "k-NN",
    "NaiveBayes": "NaiveBayes",
    "AdaBoostClassifier": "AdaBoost",
    "LinearDiscriminantAnalysis": "LDA",
    "QuadraticDiscriminantAnalysis": "QDA",
    "MLPClassifier": "MLP",
    "BaggingClassifier": "Bagging",
    "StochasticGradientDescent": "SGD",
    "DummyClassifier": "Dummy",
    "LinearRegression": "Linear",
    "RandomForestRegressor": "RandForest",
    "GradientBoostingRegressor": "GradBoost",
    "XGBoostRegressor": "XGBoost",
    "LightGBMRegressor": "LightGBM",
    "CatBoostRegressor": "CatBoost",
    "SVR": "SVR",
    "DecisionTreeRegressor": "DecTree",
    "KNeighborsRegressor": "k-NN",
    "Lasso": "Lasso",
    "Ridge": "Ridge",
    "ElasticNet": "ElasticNet",
    "LassoLars": "LassoLars",
    "HuberRegressor": "Huber",
    "BayesianRidge": "BayesRidge",
}

PARAMS = {
    "LogisticRegression": "max_iter=1000",
    "RandomForestClassifier": "n_estimators=100",
    "GradientBoostingClassifier": "n_estimators=100",
    "XGBoostClassifier": "n_estimators=100",
    "LightGBMClassifier": "n_estimators=100, lr=0.1",
    "CatBoostClassifier": "iterations=100, silent",
    "SVC": "kernel=rbf",
    "DecisionTreeClassifier": "default",
    "KNeighborsClassifier": "n_neighbors=5",
    "NaiveBayes": "GaussianNB",
    "AdaBoostClassifier": "n_estimators=50",
    "LinearDiscriminantAnalysis": "default",
    "QuadraticDiscriminantAnalysis": "default",
    "MLPClassifier": "hidden=(100,), max_iter=1000",
    "BaggingClassifier": "n_estimators=50",
    "StochasticGradientDescent": "max_iter=1000, tol=1e-3",
    "DummyClassifier": "strategy=stratified",
    "LinearRegression": "default",
    "RandomForestRegressor": "n_estimators=100",
    "GradientBoostingRegressor": "n_estimators=100",
    "XGBoostRegressor": "n_estimators=100",
    "LightGBMRegressor": "n_estimators=100",
    "CatBoostRegressor": "iterations=100, silent",
    "SVR": "default",
    "DecisionTreeRegressor": "default",
    "KNeighborsRegressor": "n_neighbors=5",
    "Lasso": "alpha=0.1",
    "Ridge": "alpha=1.0",
    "ElasticNet": "alpha=0.1, l1_ratio=0.7",
    "LassoLars": "alpha=0.1",
    "HuberRegressor": "default",
    "BayesianRidge": "default",
}

#: The notebook's seventeen sections and the target each one measures against.
#: ``target`` is read from the source (``target_score = ...`` in every cell), not
#: invented here.  ``rule`` is how the cell picks its winner.
METRICS: List[Dict[str, Any]] = [
    {
        "key": "AccExact",
        "label": "Accuracy",
        "section": 1,
        "source": "notebook",
        "target": 0.98,
        "raw": "accuracy_score(y_true, y_pred)",
        "norm": "v / 0.98",
        "rule": "closest",
        "families": "both",
        "note": "Exact-match accuracy on the same array the model was fitted on. "
        "For regression targets this is the share of predictions that equal the target "
        "to the last bit, so it collapses to ~0.000.",
    },
    {
        "key": "Correlation",
        "label": "Correlation",
        "section": 2,
        "source": "notebook",
        "target": 0.98,
        "raw": "np.corrcoef(y_true, y_pred)[0, 1]",
        "norm": "v / 0.98",
        "rule": "closest",
        "families": "both",
        "note": "Pearson correlation between target and prediction.",
    },
    {
        "key": "MAE",
        "label": "MAE",
        "section": 3,
        "source": "notebook",
        "target": 0.01,
        "raw": "mean|y_true - y_pred|",
        "norm": "1 / (1 + v / 0.01)",
        "rule": "closest",
        "families": "both",
        "note": "Mean absolute error. For classifiers the target is the class code, "
        "so this is really an error rate on 0/1 labels.",
    },
    {
        "key": "MSE",
        "label": "MSE",
        "section": 4,
        "source": "notebook",
        "target": 0.01,
        "raw": "mean((y_true - y_pred)^2)",
        "norm": "1 / (1 + v / 0.01)",
        "rule": "closest",
        "families": "both",
        "note": "Mean squared error, same target split as MAE.",
    },
    {
        "key": "R2",
        "label": "R\u00b2",
        "section": 5,
        "source": "notebook",
        "target": 1.0,
        "raw": "1 - SS_res / SS_tot",
        "norm": "v / 1.0",
        "rule": "closest",
        "families": "both",
        "note": "Coefficient of determination, computed on class codes for classifiers.",
    },
    {
        "key": "Skewness",
        "label": "Skewness",
        "section": 6,
        "source": "notebook",
        "target": 0.0,
        "raw": "skew(y_pred - y_true)",
        "norm": "1 - |v|",
        "rule": "closest",
        "families": "both",
        "note": "Skew of the residual, so zero is the good value.",
    },
    {
        "key": "Kurtosis",
        "label": "Kurtosis",
        "section": 7,
        "source": "notebook",
        "target": 3.0,
        "raw": "kurtosis(y_pred - y_true), excess",
        "norm": "1 - |v - 3.0| / 3.0",
        "rule": "closest",
        "families": "both",
        "note": "scipy returns excess kurtosis (normal = 0) but the cell compares it to 3.0.",
    },
    {
        "key": "ROC_AUC",
        "label": "ROC-AUC",
        "section": 8,
        "source": "notebook",
        "target": 0.98,
        "raw": "roc_auc_score(y_true, predict_proba)",
        "norm": "v / 0.98",
        "rule": "closest",
        "families": "classification",
        "note": "Classifiers only; the section has no regression loop.",
    },
    {
        "key": "Precision",
        "label": "Precision",
        "section": 9,
        "source": "notebook",
        "target": 1.0,
        "raw": "precision_score(..., average='weighted')",
        "norm": "v / 1.0",
        "rule": "closest",
        "families": "both",
        "note": "Weighted for classifiers; regressors are binarised at the training median.",
    },
    {
        "key": "Recall",
        "label": "Recall",
        "section": 10,
        "source": "notebook",
        "target": 1.0,
        "raw": "recall_score(..., average='weighted')",
        "norm": "v / 1.0",
        "rule": "closest",
        "families": "both",
        "note": "The regression loop passes continuous y to recall_score, which raises; "
        "the notebook prints 'Skipping' and drops those rows.",
    },
    {
        "key": "F1",
        "label": "F1",
        "section": 11,
        "source": "notebook",
        "target": 1.0,
        "raw": "f1_score(..., average='weighted')",
        "norm": "v / 1.0",
        "rule": "closest",
        "families": "both",
        "note": "Weighted for classifiers; regressors are binarised at the training median.",
    },
    {
        "key": "Kappa",
        "label": "Kappa",
        "section": 12,
        "source": "notebook",
        "target": 1.0,
        "raw": "cohen_kappa_score(y_true, y_pred)",
        "norm": "v / 1.0",
        "rule": "closest",
        "families": "both",
        "note": "Cohen's kappa on binarised targets for both families.",
    },
    {
        "key": "BalAcc",
        "label": "Bal. acc.",
        "section": 13,
        "source": "notebook",
        "target": 1.0,
        "raw": "balanced_accuracy_score(y_true, y_pred)",
        "norm": "v / 1.0",
        "rule": "closest",
        "families": "both",
        "note": "Balanced accuracy on binarised targets for both families.",
    },
    {
        "key": "MCC",
        "label": "MCC",
        "section": 14,
        "source": "notebook",
        "target": 1.0,
        "raw": "matthews_corrcoef(y_true, y_pred)",
        "norm": "v / 1.0",
        "rule": "closest",
        "families": "both",
        "note": "Matthews correlation on binarised targets for both families.",
    },
    {
        "key": "LogLoss",
        "label": "Log loss",
        "section": 15,
        "source": "notebook",
        "target": 0.0,
        "raw": "log_loss(y_true, sigmoid(y_pred))",
        "norm": "1 / (1 + v)",
        "rule": "closest",
        "families": "both",
        "note": "The cell pushes predictions through a sigmoid first, including regressor output. "
        "The section target is 0.0, which cannot be divided by; the page normalises as 1/(1+v).",
    },
    {
        "key": "CMAcc",
        "label": "CM acc.",
        "section": 16,
        "source": "notebook",
        "target": 1.0,
        "raw": "(TP + TN) / total, from confusion_matrix",
        "norm": "v / 1.0",
        "rule": "closest",
        "families": "classification",
        "note": "confusion_matrix raises on continuous predictions, so every regressor is skipped.",
    },
    {
        "key": "RMSE",
        "label": "RMSE",
        "section": None,
        "source": "added",
        "target": 0.01,
        "raw": "sqrt(mean((y_true - y_pred)^2))",
        "norm": "1 / (1 + v / 0.01)",
        "rule": "closest",
        "families": "both",
        "note": "Added: the root of the notebook's own MSE, on the same residual.",
    },
    {
        "key": "MedAE",
        "label": "MedAE",
        "section": None,
        "source": "added",
        "target": 0.01,
        "raw": "median|y_true - y_pred|",
        "norm": "1 / (1 + v / 0.01)",
        "rule": "closest",
        "families": "both",
        "note": "Added: median absolute error, the robust twin of MAE.",
    },
    {
        "key": "ExplVar",
        "label": "Expl. var.",
        "section": None,
        "source": "added",
        "target": 1.0,
        "raw": "1 - Var(residual) / Var(y_true)",
        "norm": "v / 1.0",
        "rule": "closest",
        "families": "both",
        "note": "Added: explained variance, unbiased by the mean error that R\u00b2 punishes.",
    },
    {
        "key": "Specificity",
        "label": "Specificity",
        "section": None,
        "source": "added",
        "target": 1.0,
        "raw": "TN / (TN + FP)",
        "norm": "v / 1.0",
        "rule": "closest",
        "families": "classification",
        "note": "Added: the true-negative rate, the one side of the confusion matrix the notebook never scores.",
    },
]

#: Section 17's seven metrics.  Note that its ``Accuracy`` is a Pearson r, while
#: section 1's ``Accuracy`` is exact-match accuracy: two different quantities that
#: share a name in the notebook.
COMBINE_KEYS = ["Accuracy", "Correlation", "MAE", "MSE", "R2", "Skewness", "Kurtosis"]

SECTION_REVIEW: Dict[int, Dict[str, str]] = {
    1: {
        "flag": "broken",
        "note": "accuracy_score on continuous targets: almost no prediction matches exactly, "
        "so the column is zeros. The saved notebook has no output for this cell.",
    },
    2: {
        "flag": "mixed",
        "note": "Correlation is valid for both families, but the single table ranks them together.",
    },
    3: {
        "flag": "mixed",
        "note": "Classifiers are scored on class codes, so this is a 0/1 error rate next to a real MAE.",
    },
    4: {"flag": "mixed", "note": "Same target mix as MAE, squared."},
    5: {"flag": "mixed", "note": "R\u00b2 on class codes for classifiers, on y for regressors."},
    6: {
        "flag": "mixed",
        "note": "Residual skew across both families; the residual scales are not comparable.",
    },
    7: {
        "flag": "broken",
        "note": "Excess kurtosis compared against 3.0, so the normalisation punishes every model.",
    },
    8: {"flag": "ok", "note": "Classifiers only, probabilities, thresholded class target."},
    9: {"flag": "ok", "note": "Weighted precision on the binarised target."},
    10: {
        "flag": "mixed",
        "note": "The regression loop passes continuous y to recall_score and the notebook skips those rows.",
    },
    11: {"flag": "ok", "note": "Weighted F1 on the binarised target."},
    12: {"flag": "ok", "note": "Cohen's kappa on the binarised target."},
    13: {"flag": "ok", "note": "Balanced accuracy on the binarised target."},
    14: {"flag": "ok", "note": "Matthews correlation on the binarised target."},
    15: {
        "flag": "broken",
        "note": "Predictions go through a sigmoid before log_loss, regressor output included.",
    },
    16: {
        "flag": "broken",
        "note": "confusion_matrix raises on continuous predictions; every regressor is skipped.",
    },
    17: {
        "flag": "ok",
        "note": "Four linear models on raw X, seven metrics, seven schemes. The saved run reports "
        "Ridge at 0.6845 mean and 0.7377 on Balanced.",
    },
}

QUIRKS: List[Dict[str, str]] = [
    {
        "title": "The winner is the model closest to a target, not the best one",
        "body": "Every section ends with argmin |Testing Score - target|, with a different target per metric "
        "(0.98, 0.01, 1.0, 3.0 ...). A model can win by being mediocre in exactly the right amount.",
    },
    {
        "title": "Two different metrics called Accuracy",
        "body": "Section 1 scores accuracy_score; section 17 defines Accuracy as stats.pearsonr. "
        "The arena keeps them apart: column 1 is exact-match, the score column uses the Pearson version.",
    },
    {
        "title": "Two families in one table",
        "body": "Classifiers are scored on class codes and regressors on y in the same ranking, "
        "which is why LogisticRegression wins MAE and MSE with 0.0100.",
    },
    {
        "title": "Kurtosis reference is 3.0",
        "body": "scipy.stats.kurtosis returns excess kurtosis, whose normal value is 0; comparing it to 3.0 "
        "makes the score negative for nearly every model.",
    },
    {
        "title": "Training and testing, side by side",
        "body": "Each section prints Training Score, Testing Score and their difference. "
        "The arena keeps all three for every metric, so an overfit model shows up as a large gap.",
    },
    {
        "title": "Four models, not thirty-two",
        "body": "Cell 40 defines the combination optimiser, but the saved run in cell 41 evaluates only "
        "HuberRegressor, LinearRegression, Ridge and Lasso on raw X.",
    },
    {
        "title": "The diabetes file is unused",
        "body": "Cell 2 assigns the path string to the name pd.read_csv instead of calling it; "
        "diabetes (1).csv never enters the pipeline.",
    },
    {
        "title": "The saved cell 46 is stale",
        "body": "It prints a table for four models, but its __main__ block refers to a global 'models' "
        "that the notebook never defines at module level.",
    },
]


def _zoo() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from sklearn.discriminant_analysis import (
        LinearDiscriminantAnalysis,
        QuadraticDiscriminantAnalysis,
    )
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import (
        AdaBoostClassifier,
        BaggingClassifier,
        GradientBoostingClassifier,
        GradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.linear_model import (
        BayesianRidge,
        ElasticNet,
        HuberRegressor,
        Lasso,
        LassoLars,
        LinearRegression,
        LogisticRegression,
        Ridge,
        SGDClassifier,
    )
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC, SVR
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    classifiers: Dict[str, Any] = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForestClassifier": RandomForestClassifier(n_estimators=100, random_state=42),
        "GradientBoostingClassifier": GradientBoostingClassifier(n_estimators=100, random_state=42),
        "SVC": SVC(kernel="rbf", random_state=42),
        "DecisionTreeClassifier": DecisionTreeClassifier(random_state=42),
        "KNeighborsClassifier": KNeighborsClassifier(n_neighbors=5),
        "NaiveBayes": GaussianNB(),
        "AdaBoostClassifier": AdaBoostClassifier(n_estimators=50, random_state=42),
        "LinearDiscriminantAnalysis": LinearDiscriminantAnalysis(),
        "QuadraticDiscriminantAnalysis": QuadraticDiscriminantAnalysis(),
        "MLPClassifier": MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, random_state=42),
        "BaggingClassifier": BaggingClassifier(n_estimators=50, random_state=42),
        "StochasticGradientDescent": SGDClassifier(max_iter=1000, tol=1e-3, random_state=42),
        "DummyClassifier": DummyClassifier(strategy="stratified", random_state=42),
    }
    regressors: Dict[str, Any] = {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=100, random_state=42),
        "GradientBoostingRegressor": GradientBoostingRegressor(n_estimators=100, random_state=42),
        "SVR": SVR(),
        "DecisionTreeRegressor": DecisionTreeRegressor(random_state=42),
        "KNeighborsRegressor": KNeighborsRegressor(n_neighbors=5),
        "Lasso": Lasso(alpha=0.1),
        "Ridge": Ridge(alpha=1.0),
        "ElasticNet": ElasticNet(alpha=0.1, l1_ratio=0.7),
        "LassoLars": LassoLars(alpha=0.1),
        "HuberRegressor": HuberRegressor(),
        "BayesianRidge": BayesianRidge(),
    }
    try:
        from xgboost import XGBClassifier, XGBRegressor

        classifiers["XGBoostClassifier"] = XGBClassifier(n_estimators=100, random_state=42)
        regressors["XGBoostRegressor"] = XGBRegressor(n_estimators=100, random_state=42)
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier, LGBMRegressor

        classifiers["LightGBMClassifier"] = LGBMClassifier(
            n_estimators=100, learning_rate=0.1, verbosity=-1
        )
        regressors["LightGBMRegressor"] = LGBMRegressor(
            n_estimators=100, learning_rate=0.1, verbosity=-1
        )
    except ImportError:
        pass
    try:
        from catboost import CatBoostClassifier, CatBoostRegressor

        classifiers["CatBoostClassifier"] = CatBoostClassifier(
            iterations=100, silent=True, random_state=42
        )
        regressors["CatBoostRegressor"] = CatBoostRegressor(
            iterations=100, silent=True, random_state=42
        )
    except ImportError:
        pass
    return classifiers, regressors


def _prepare() -> Dict[str, Any]:
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    rng = np.random.RandomState(SEED)
    x = rng.randn(1000, 5)
    y = np.sum(x, axis=1) + rng.randn(1000) * 0.1
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    scaler = StandardScaler().fit(x_train)
    poly = PolynomialFeatures(degree=2, include_bias=False).fit(scaler.transform(x_train))
    x_train_t = poly.transform(scaler.transform(x_train))
    x_test_t = poly.transform(scaler.transform(x_test))
    median = float(np.median(y_train))
    return {
        "x_train": x_train_t,
        "x_test": x_test_t,
        "y_train": y_train,
        "y_test": y_test,
        "y_train_class": (y_train > median).astype(int),
        "y_test_class": (y_test > median).astype(int),
        "poly_features": x_train_t.shape[1],
        "rows_train": x_train_t.shape[0],
        "rows_test": x_test_t.shape[0],
    }


def _safe(fn: Callable[[], float]) -> Optional[float]:
    try:
        value = float(fn())
    except Exception:  # noqa: BLE001 - the notebook itself skips these rows
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def _pearson(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _skew(values: np.ndarray) -> Optional[float]:
    centred = values - values.mean()
    second = float(np.mean(centred**2))
    if second == 0:
        return None
    return float(np.mean(centred**3) / second**1.5)


def _kurtosis(values: np.ndarray) -> Optional[float]:
    centred = values - values.mean()
    second = float(np.mean(centred**2))
    if second == 0:
        return None
    return float(np.mean(centred**4) / second**2 - 3.0)


def _residual_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Optional[float]]:
    residual = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    mse = float(np.mean(residual**2))
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((np.asarray(y_true, dtype=float) - np.mean(y_true)) ** 2))
    var_true = float(np.var(y_true))
    return {
        "AccExact": _safe(lambda: np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "Correlation": _pearson(np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)),
        "MAE": float(np.mean(np.abs(residual))),
        "MSE": mse,
        "R2": 1.0 - ss_res / ss_tot if ss_tot else None,
        "Skewness": _skew(residual),
        "Kurtosis": _kurtosis(residual),
        "RMSE": math.sqrt(mse),
        "MedAE": float(np.median(np.abs(residual))),
        "ExplVar": (1.0 - float(np.var(residual)) / var_true) if var_true else None,
    }


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -60, 60)))


def _proba(model: Any, x: np.ndarray) -> np.ndarray:
    """Class-1 probability, however the estimator exposes it."""
    try:
        proba = model.predict_proba(x)
        if proba.ndim == 2 and proba.shape[1] > 1:
            return np.asarray(proba[:, 1], dtype=float)
    except (AttributeError, NotImplementedError):
        pass
    try:
        decision = np.asarray(model.decision_function(x)).ravel()
        return _sigmoid(decision)
    except (AttributeError, NotImplementedError):
        return np.asarray(model.predict(x), dtype=float)


def _classification_sections(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray,
) -> Dict[str, Optional[float]]:
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        cohen_kappa_score,
        confusion_matrix,
        f1_score,
        log_loss,
        matthews_corrcoef,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    out = _residual_metrics(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out.update(
        {
            "ROC_AUC": _safe(lambda: roc_auc_score(y_true, proba)),
            "Precision": _safe(
                lambda: precision_score(y_true, y_pred, average="weighted", zero_division=0)
            ),
            "Recall": _safe(
                lambda: recall_score(y_true, y_pred, average="weighted", zero_division=0)
            ),
            "F1": _safe(lambda: f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "Kappa": _safe(lambda: cohen_kappa_score(y_true, y_pred)),
            "BalAcc": _safe(lambda: balanced_accuracy_score(y_true, y_pred)),
            "MCC": _safe(lambda: matthews_corrcoef(y_true, y_pred)),
            "LogLoss": _safe(
                lambda: log_loss(y_true, _sigmoid(np.asarray(y_pred, dtype=float)), labels=[0, 1])
            ),
            "CMAcc": _safe(lambda: accuracy_score(y_true, y_pred)),
            "Specificity": _safe(lambda: tn / (tn + fp) if (tn + fp) else 0.0),
        }
    )
    out["cm"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}  # type: ignore[assignment]
    return out


def _regression_sections(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_true_class: np.ndarray,
    y_pred_class: np.ndarray,
    median: float,
) -> Dict[str, Optional[float]]:
    from sklearn.metrics import (
        balanced_accuracy_score,
        cohen_kappa_score,
        f1_score,
        log_loss,
        matthews_corrcoef,
        precision_score,
        recall_score,
    )

    out = _residual_metrics(y_true, y_pred)
    out.update(
        {
            # Sections 8 and 16 never reach the regression loop, or raise there.
            "ROC_AUC": None,
            "CMAcc": None,
            "Precision": _safe(
                lambda: precision_score(y_true_class, y_pred_class, zero_division=0)
            ),
            # The notebook passes the continuous y here; sklearn raises and the row is dropped.
            "Recall": _safe(
                lambda: recall_score(y_true, y_pred, average="weighted", zero_division=0)
            ),
            "F1": _safe(lambda: f1_score(y_true_class, y_pred_class, zero_division=0)),
            "Kappa": _safe(lambda: cohen_kappa_score(y_true_class, y_pred_class)),
            "BalAcc": _safe(lambda: balanced_accuracy_score(y_true_class, y_pred_class)),
            "MCC": _safe(lambda: matthews_corrcoef(y_true_class, y_pred_class)),
            "LogLoss": _safe(
                lambda: log_loss(y_true_class, _sigmoid(np.asarray(y_pred, dtype=float)))
            ),
            "Specificity": None,
        }
    )
    return out


def _normalise(metric: Dict[str, Any], value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    ref = metric["target"]
    key = metric["key"]
    if key in {"MAE", "MSE", "RMSE", "MedAE"}:
        return 1.0 / (1.0 + value / ref)
    if key == "LogLoss":
        return 1.0 / (1.0 + value)
    if key == "Kurtosis":
        return 1.0 - abs(value - ref) / ref
    if key == "Skewness":
        return 1.0 - abs(value - ref)
    return value / ref


def _combine_norm(raw: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    """Section 17's normalisation, applied to the seven combination metrics."""
    out: Dict[str, Optional[float]] = {}
    # Section 17 defines its Accuracy as a Pearson r, not exact-match accuracy.
    out["Accuracy"] = raw.get("Correlation")
    out["Correlation"] = raw.get("Correlation")
    for key in ("MAE", "MSE", "R2", "Skewness", "Kurtosis"):
        out[key] = raw.get(key)
    refs = {
        "Accuracy": 0.98,
        "Correlation": 0.98,
        "MAE": 0.01,
        "MSE": 0.01,
        "R2": 1.0,
        "Skewness": 0.0,
        "Kurtosis": 3.0,
    }
    for key, value in list(out.items()):
        if value is None:
            continue
        ref = refs[key]
        if key in {"MAE", "MSE"}:
            out[key] = 1.0 / (1.0 + value / ref)
        elif key == "Kurtosis":
            out[key] = 1.0 - abs(value - ref) / ref
        elif key == "Skewness":
            out[key] = 1.0 - abs(value - ref)
        else:
            out[key] = value / ref
    return out


def _clean(value: Any) -> Any:
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _rankable(metric: Dict[str, Any]) -> bool:
    return metric["key"] != "Score"


def _rank_columns(
    models: List[Dict[str, Any]], metrics: List[Dict[str, Any]], by_delta: bool
) -> None:
    """Rank each metric column. ``by_delta`` follows the notebook: closest to target."""
    for metric in metrics:
        key = metric["key"]
        if not _rankable(metric):
            continue

        def order(row: Dict[str, Any]) -> float:
            if by_delta and key != "Score":
                delta = row["delta"].get(key)
                return delta if delta is not None else float("inf")
            value = row["norm"].get(key)
            return -value if value is not None else float("inf")

        pool = [row for row in models if row["norm"].get(key) is not None]
        ordered = sorted(pool, key=order)
        total = len(ordered)
        position = 0
        while position < total:
            reference = order(ordered[position])
            end = position
            while end + 1 < total and abs(order(ordered[end + 1]) - reference) < 1e-12:
                end += 1
            rank = position + 1
            pct = 1.0 - (rank - 1) / max(total - 1, 1)
            for index in range(position, end + 1):
                ordered[index]["rank"][key] = rank
                ordered[index]["pct"][key] = round(pct, 4)
            position = end + 1


def build_payload() -> Dict[str, Any]:
    warnings.filterwarnings("ignore")
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    data = _prepare()
    classifiers, regressors = _zoo()

    family_label = {"classification": "Classification", "regression": "Regression"}
    raw_models: List[Dict[str, Any]] = []
    missing: Dict[str, List[str]] = {"classification": [], "regression": []}

    for family, pool, snapshot_key in (
        ("classification", classifiers, "classifiers"),
        ("regression", regressors, "regressors"),
    ):
        for name in snapshot["models"][snapshot_key]:
            model = pool.get(name)
            if model is None:
                missing[family].append(name)
                continue
            try:
                if family == "classification":
                    model.fit(data["x_train"], data["y_train_class"])
                    pred_train = np.asarray(model.predict(data["x_train"]), dtype=float)
                    pred_test = np.asarray(model.predict(data["x_test"]), dtype=float)
                    proba_train = _proba(model, data["x_train"])
                    proba_test = _proba(model, data["x_test"])
                    train_raw = _classification_sections(
                        data["y_train_class"], pred_train.astype(int), proba_train
                    )
                    test_raw = _classification_sections(
                        data["y_test_class"], pred_test.astype(int), proba_test
                    )
                    train_raw.pop("cm", None)
                    cm = test_raw.pop("cm", None)
                    proba_kind = "predict_proba"
                else:
                    model.fit(data["x_train"], data["y_train"])
                    pred_train = np.asarray(model.predict(data["x_train"]), dtype=float)
                    pred_test = np.asarray(model.predict(data["x_test"]), dtype=float)
                    median = float(np.median(data["y_train"]))
                    train_raw = _regression_sections(
                        data["y_train"],
                        pred_train,
                        (data["y_train"] > median).astype(int),
                        (pred_train > median).astype(int),
                        median,
                    )
                    test_raw = _regression_sections(
                        data["y_test"],
                        pred_test,
                        (data["y_test"] > median).astype(int),
                        (pred_test > median).astype(int),
                        median,
                    )
                    cm = None
                    proba_kind = None
            except Exception as exc:  # noqa: BLE001 - a failed estimator must still be shown
                missing[family].append(f"{name}: {type(exc).__name__}")
                continue

            row: Dict[str, Any] = {
                "name": name,
                "short": SHORT.get(name, name),
                "params": PARAMS.get(name, "default"),
                "family": family_label[family],
                "family_key": family,
                "proba": proba_kind,
                "train": {},
                "test": {},
                "diff": {},
                "norm": {},
                "delta": {},
                "combine": _combine_norm(test_raw),
                "cm": cm,
                "rank": {},
                "pct": {},
            }
            for metric in METRICS:
                key = metric["key"]
                train_value = train_raw.get(key)
                test_value = test_raw.get(key)
                row["train"][key] = _clean(train_value)
                row["test"][key] = _clean(test_value)
                row["diff"][key] = _clean(
                    None
                    if (train_value is None or test_value is None)
                    else test_value - train_value
                )
                row["norm"][key] = _clean(_normalise(metric, test_value))
                row["delta"][key] = _clean(
                    None if test_value is None else abs(test_value - metric["target"])
                )
            raw_models.append(row)

    schemes = snapshot["schemes"]
    notebook_metrics = COMBINE_KEYS
    weight_table: Dict[str, Dict[str, float]] = {
        name: {key: float(schemes["weights"][name].get(key, 0.0)) for key in notebook_metrics}
        for name in schemes["names"]
    }

    for row in raw_models:
        if row["family_key"] != "regression":
            continue
        scores = {
            name: sum(
                weight_table[name][key] * (row["combine"].get(key) or 0.0)
                for key in notebook_metrics
            )
            for name in schemes["names"]
        }
        row["scores"] = {name: round(value, 4) for name, value in scores.items()}
        row["mean"] = round(float(np.mean(list(scores.values()))), 4)
        row["best"] = round(float(np.max(list(scores.values()))), 4)
        row["norm"]["Score"] = row["mean"]

    for row in raw_models:
        if row["family_key"] == "classification":
            row["norm"]["Score"] = None
            row["delta"]["Score"] = None

    _rank_columns(raw_models, METRICS + [{"key": "Score"}], by_delta=True)

    winners: Dict[str, Any] = {}
    for metric in METRICS:
        key = metric["key"]
        pool = [row for row in raw_models if row["delta"].get(key) is not None]
        if not pool:
            continue
        best = min(row["delta"][key] for row in pool)
        tied = [row["short"] for row in pool if abs(row["delta"][key] - best) < 1e-12]
        winners[key] = {
            "target": metric["target"],
            "delta": round(best, 6),
            "models": tied,
        }

    scheme_winners = []
    regressions = [row for row in raw_models if row["family_key"] == "regression"]
    for name in schemes["names"]:
        best = max(regressions, key=lambda row: row["scores"][name])
        scheme_winners.append(
            {
                "name": name,
                "label": name.replace("_", " "),
                "weights": weight_table[name],
                "model": best["short"],
                "full": best["name"],
                "score": best["scores"][name],
            }
        )
    overall = max(regressions, key=lambda row: row["mean"])

    for row in raw_models:
        if row["family_key"] != "classification":
            continue
        wins = 0
        for metric in METRICS:
            key = metric["key"]
            value = row["norm"].get(key)
            if value is None:
                continue
            pool = [r["norm"][key] for r in raw_models if r["norm"].get(key) is not None]
            if abs(value - max(pool)) < 1e-12:
                wins += 1
        row["wins"] = wins

    raw_models.sort(
        key=lambda row: (row["family_key"] != "regression", -(row.get("mean") or 0), row["short"])
    )

    sections = []
    for section in snapshot["sections"]:
        review = SECTION_REVIEW.get(section["n"], {})
        sections.append(
            {**section, "flag": review.get("flag", "mixed"), "note": review.get("note", "")}
        )

    payload: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notebook": {
            "sha256": snapshot["source"]["sha256"],
            "sha8": snapshot["source"]["sha256"][:8],
            "cells": snapshot["source"]["cells"],
            "code_cells": snapshot["source"]["code_cells"],
            "markdown_cells": snapshot["source"]["markdown_cells"],
            "bytes": snapshot["source"]["bytes"],
        },
        "run": {
            "seed": SEED,
            "samples": 1000,
            "features": 5,
            "poly_features": data["poly_features"],
            "train": data["rows_train"],
            "test": data["rows_test"],
            "split": "80 / 20, random_state=42",
            "recipe": "X = randn(1000, 5); y = sum(X) + 0.1 * randn(1000)",
        },
        "metrics": METRICS,
        "models": raw_models,
        "winners": winners,
        "schemes": scheme_winners,
        "overall": {
            "model": overall["name"],
            "short": overall["short"],
            "mean": overall["mean"],
            "best": overall["best"],
        },
        "missing": missing,
        "sections": sections,
        "quirks": QUIRKS,
        "replay": snapshot["replay"],
        "combine_keys": COMBINE_KEYS,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    payload["run_id"] = digest[:12]
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(OUTPUT))
    args = parser.parse_args()
    payload = build_payload()
    template = TEMPLATE.read_text(encoding="utf-8")
    if PLACEHOLDER not in template:
        raise SystemExit(f"placeholder {PLACEHOLDER} missing from {TEMPLATE}")
    page = template.replace(PLACEHOLDER, json.dumps(payload, separators=(",", ":")))
    out = Path(args.out)
    out.write_text(page, encoding="utf-8")
    models = payload["models"]
    print(
        f"wrote {out} - {len(models)} models, {len(payload['metrics'])} metrics, "
        f"{len(payload['schemes'])} schemes; overall {payload['overall']['model']} "
        f"(mean {payload['overall']['mean']:.4f}); run {payload['run_id']} "
        f"({out.stat().st_size // 1024} KB)"
    )
    for family, names in payload["missing"].items():
        if names:
            print(f"missing {family}:", names)


if __name__ == "__main__":
    main()
