"""A small, dependency-tolerant model zoo used by :class:`ModelBenchmark`.

scikit-learn is the only required source of estimators.  The gradient-boosting
libraries (XGBoost, LightGBM, CatBoost) are optional: when they are installed
their models are added to the zoo automatically, otherwise the library still
imports and benchmarks the scikit-learn models.

Nothing is imported at module import time except ``inspect`` and ``typing``;
the heavy imports happen inside :func:`get_classification_models` so
``import lono_libs`` stays fast and works without scikit-learn.
"""

from __future__ import annotations

import inspect
from typing import Any, Dict, Optional

__all__ = [
    "create_model_instance",
    "get_classification_models",
    "get_regression_models",
    "model_names",
]


def _accepts(cls: Any, parameter: str) -> bool:
    try:
        return parameter in inspect.signature(cls).parameters
    except (TypeError, ValueError):  # pragma: no cover - C extensions
        return False


def _sklearn_zoo() -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Return ``(classifiers, regressors)`` from scikit-learn."""

    try:
        from sklearn.dummy import DummyClassifier, DummyRegressor
        from sklearn.ensemble import (
            AdaBoostClassifier,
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
    except ImportError:  # pragma: no cover - exercised when sklearn is absent
        return {}, {}

    classifiers = {
        "LogisticRegression": LogisticRegression,
        "RandomForestClassifier": RandomForestClassifier,
        "GradientBoostingClassifier": GradientBoostingClassifier,
        "SVC": SVC,
        "DecisionTreeClassifier": DecisionTreeClassifier,
        "KNeighborsClassifier": KNeighborsClassifier,
        "NaiveBayes": GaussianNB,
        "AdaBoostClassifier": AdaBoostClassifier,
        "StochasticGradientDescent": SGDClassifier,
        "DummyClassifier": DummyClassifier,
        "MLPClassifier": MLPClassifier,
    }
    regressors = {
        "LinearRegression": LinearRegression,
        "RandomForestRegressor": RandomForestRegressor,
        "GradientBoostingRegressor": GradientBoostingRegressor,
        "SVR": SVR,
        "DecisionTreeRegressor": DecisionTreeRegressor,
        "KNeighborsRegressor": KNeighborsRegressor,
        "Lasso": Lasso,
        "Ridge": Ridge,
        "ElasticNet": ElasticNet,
        "HuberRegressor": HuberRegressor,
        "BayesianRidge": BayesianRidge,
        "DummyRegressor": DummyRegressor,
    }
    return classifiers, regressors


def _boosting_zoo() -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Optional gradient-boosting estimators, one guard per library."""

    classifiers: Dict[str, Any] = {}
    regressors: Dict[str, Any] = {}
    try:
        from xgboost import XGBClassifier, XGBRegressor

        classifiers["XGBoostClassifier"] = XGBClassifier
        regressors["XGBoostRegressor"] = XGBRegressor
    except ImportError:  # pragma: no cover - optional dependency
        pass
    try:
        from lightgbm import LGBMClassifier, LGBMRegressor

        classifiers["LightGBMClassifier"] = LGBMClassifier
        regressors["LightGBMRegressor"] = LGBMRegressor
    except ImportError:  # pragma: no cover - optional dependency
        pass
    try:
        from catboost import CatBoostClassifier, CatBoostRegressor

        classifiers["CatBoostClassifier"] = CatBoostClassifier
        regressors["CatBoostRegressor"] = CatBoostRegressor
    except ImportError:  # pragma: no cover - optional dependency
        pass
    return classifiers, regressors


#: Default constructor arguments that keep a benchmark run quiet and fast.
_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "LogisticRegression": {"max_iter": 1000},
    "SVC": {"kernel": "rbf"},
    "KNeighborsClassifier": {"n_neighbors": 5},
    "AdaBoostClassifier": {"n_estimators": 50},
    "MLPClassifier": {"hidden_layer_sizes": (100,), "max_iter": 1000},
    "StochasticGradientDescent": {"max_iter": 1000, "tol": 1e-3},
    "DummyClassifier": {"strategy": "stratified"},
    "DummyRegressor": {"strategy": "mean"},
    "Lasso": {"alpha": 0.1},
    "Ridge": {"alpha": 1.0},
    "ElasticNet": {"alpha": 0.1, "l1_ratio": 0.7},
    "KNeighborsRegressor": {"n_neighbors": 5},
    "XGBoostClassifier": {"n_jobs": 1, "verbosity": 0},
    "XGBoostRegressor": {"n_jobs": 1, "verbosity": 0},
    "LightGBMClassifier": {"n_jobs": 1, "verbose": -1},
    "LightGBMRegressor": {"n_jobs": 1, "verbose": -1},
    "CatBoostClassifier": {"verbose": False, "allow_writing_files": False},
    "CatBoostRegressor": {"verbose": False, "allow_writing_files": False},
}


def _registry(task: str) -> Dict[str, Any]:
    classifiers, regressors = _sklearn_zoo()
    extra_classifiers, extra_regressors = _boosting_zoo()
    classifiers.update(extra_classifiers)
    regressors.update(extra_regressors)
    return classifiers if task == "classification" else regressors


def model_names(task: str = "classification") -> list[str]:
    """Names available for the requested task."""

    return sorted(_registry(task))


def create_model_instance(
    model_name: str,
    model_type: str = "classification",
    random_state: Optional[int] = None,
    n_estimators: Optional[int] = None,
    **kwargs: Any,
) -> Any:
    """Build one estimator with sensible defaults.

    Raises
    ------
    ValueError
        If the model is unknown or the optional dependency is missing.
    """

    registry = _registry(model_type)
    model_class = registry.get(model_name)
    if model_class is None:
        raise ValueError(
            f"model {model_name!r} of type {model_type!r} is not available; "
            f"installed models: {sorted(registry)}"
        )
    params = dict(_DEFAULTS.get(model_name, {}))
    if random_state is not None and _accepts(model_class, "random_state"):
        params["random_state"] = random_state
    if n_estimators is not None:
        if _accepts(model_class, "n_estimators"):
            params["n_estimators"] = n_estimators
        elif _accepts(model_class, "iterations"):
            params["iterations"] = n_estimators
    params.update(kwargs)
    return model_class(**params)


def get_classification_models(
    random_state: int = 42, n_estimators: int = 100, **kwargs: Any
) -> Dict[str, Any]:
    """Instantiate every available classifier."""

    models: Dict[str, Any] = {}
    for name in model_names("classification"):
        try:
            models[name] = create_model_instance(
                name, "classification", random_state, n_estimators, **kwargs
            )
        except Exception:  # noqa: BLE001 - optional library misconfiguration
            continue
    return models


def get_regression_models(
    random_state: int = 42, n_estimators: int = 100, **kwargs: Any
) -> Dict[str, Any]:
    """Instantiate every available regressor."""

    models: Dict[str, Any] = {}
    for name in model_names("regression"):
        try:
            models[name] = create_model_instance(
                name, "regression", random_state, n_estimators, **kwargs
            )
        except Exception:  # noqa: BLE001 - optional library misconfiguration
            continue
    return models
