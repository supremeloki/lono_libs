"""Registry-driven evaluation helpers.

The 1.x API keeps class-based metrics.  This module is the 2.x path: it looks
metrics up by name, accepts every input kind and returns plain dictionaries so
results are easy to log, serialise and compare.

Example
-------
>>> from lono_libs.evaluation import evaluate
>>> evaluate([0, 1, 1], [0, 1, 0])
{'accuracy': 0.666..., 'balanced_accuracy': 0.75, ...}
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from .. import registry
from ..types import MetricResult

__all__ = [
    "DEFAULT_METRICS",
    "Evaluator",
    "compare",
    "detect_task",
    "evaluate",
    "evaluate_metrics",
]

DEFAULT_METRICS: Dict[str, List[str]] = {
    "classification": [
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "cohens_kappa",
        "matthews_corrcoef",
        "hamming_loss",
    ],
    "probability": [
        "accuracy",
        "log_loss",
        "brier_score",
        "roc_auc",
    ],
    "regression": [
        "mae",
        "mse",
        "rmse",
        "r2_score",
        "explained_variance_score",
        "median_absolute_error",
        "mape",
        "smape",
    ],
    "continuous": [
        "pearson_correlation",
        "spearman_correlation",
        "mean_absolute_difference",
        "root_mean_squared_difference",
    ],
}


def detect_task(y_true: Any, y_pred: Any) -> str:
    """Guess whether the arrays describe classification, probabilities or regression."""

    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yp.ndim == 2 and yp.shape[1] >= 2:
        if np.all(yp >= 0) and np.allclose(yp.sum(axis=1), 1.0, atol=1e-6):
            return "probability"
        return "multilabel"
    if yt.ndim == 2:
        return "multilabel"
    if yt.dtype.kind in "USO":
        return "classification"
    values = np.unique(yt)
    if values.size <= 20 and np.allclose(values, np.round(values.astype(float))):
        if np.array_equal(yt, yp) or np.issubdtype(np.asarray(yp).dtype, np.integer):
            return "classification"
        return "classification"
    return "regression"


def _resolve(metrics: Optional[Iterable[str]], task: str) -> List[str]:
    if metrics is not None:
        return list(metrics)
    return DEFAULT_METRICS.get(task, DEFAULT_METRICS["classification"])


@dataclass
class Evaluator:
    """Evaluate named metrics over one or more prediction pairs."""

    metrics: Optional[Sequence[str]] = None
    ignore_errors: bool = True

    def evaluate(
        self,
        y_true: Any,
        y_pred: Any,
        metrics: Optional[Iterable[str]] = None,
        task: Optional[str] = None,
    ) -> Dict[str, float]:
        task = task or detect_task(y_true, y_pred)
        names = list(metrics) if metrics is not None else list(self.metrics or _resolve(None, task))
        result: Dict[str, float] = {}
        for name in names:
            try:
                value = registry.get_metric(name)(y_true, y_pred)
                result[name] = float(value)
            except Exception as exc:  # noqa: BLE001
                if not self.ignore_errors:
                    raise RuntimeError(f"metric {name!r} failed") from exc
        return result

    def compare(
        self,
        y_true: Any,
        y_pred: Any,
        metrics: Optional[Iterable[str]] = None,
        task: Optional[str] = None,
    ) -> List[MetricResult]:
        task = task or detect_task(y_true, y_pred)
        names = list(metrics) if metrics is not None else list(self.metrics or _resolve(None, task))
        results: List[MetricResult] = []
        for name in names:
            spec = registry.get_spec(name)
            try:
                value = float(spec.fn(y_true, y_pred))
            except Exception as exc:  # noqa: BLE001
                if not self.ignore_errors:
                    raise RuntimeError(f"metric {name!r} failed") from exc
                continue
            results.append(
                MetricResult(
                    name=spec.name,
                    category=spec.category,
                    value=value,
                    higher_is_better=spec.higher_is_better,
                    formula=spec.formula,
                )
            )
        return results


def evaluate(
    y_true: Any,
    y_pred: Any,
    metrics: Optional[Iterable[str]] = None,
    task: Optional[str] = None,
) -> Dict[str, float]:
    """Evaluate a prediction pair with the default metric set for its task."""

    return Evaluator().evaluate(y_true, y_pred, metrics=metrics, task=task)


def evaluate_metrics(
    y_true: Any,
    y_pred: Any,
    metrics: Optional[Iterable[str]] = None,
    task: Optional[str] = None,
) -> List[MetricResult]:
    """Like :func:`evaluate` but returns full :class:`MetricResult` records."""

    return Evaluator().compare(y_true, y_pred, metrics=metrics, task=task)


def compare(
    y_true: Any,
    y_pred: Any,
    metrics: Optional[Iterable[str]] = None,
    task: Optional[str] = None,
) -> List[MetricResult]:
    return evaluate_metrics(y_true, y_pred, metrics=metrics, task=task)
