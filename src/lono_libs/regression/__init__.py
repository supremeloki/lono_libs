"""Class-based regression metrics (the 1.x API).

Kept for backward compatibility; the registry versions live in
:mod:`lono_libs.metrics.regression` and implement the same formulas.
"""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

__all__ = [
    "Correlation",
    "Kurtosis",
    "MAE",
    "MSE",
    "R2Score",
    "Skewness",
]


def _as_pair(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return np.asarray(y_true, dtype=float).ravel(), np.asarray(y_pred, dtype=float).ravel()


class _LegacyMetric:
    """Base class adding the 1.x constructor arguments to every metric."""

    name: str = ""
    is_higher_better: bool = True
    weight: float = 0.0
    target_score = None

    def __init__(
        self,
        weight: float | None = None,
        target_score: float | None = None,
        **kwargs: Any,
    ) -> None:
        if weight is not None:
            self.weight = weight
        if target_score is not None:
            self.target_score = target_score
        for key, value in kwargs.items():
            setattr(self, key, value)


class Correlation(_LegacyMetric):
    name: str = "Correlation"
    is_higher_better: bool = True
    weight: float = 0.0
    target_score = 1.0

    def calculate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_true, y_pred = _as_pair(y_true, y_pred)
        if y_true.size == 0:
            return 0.0
        if y_true.size < 2:
            return 0.0
        if np.std(y_true) == 0 or np.std(y_pred) == 0:
            return float("nan")
        return float(np.corrcoef(y_true, y_pred)[0, 1])

    def calculate_from_proba(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        raise NotImplementedError("Correlation is not calculated from probability scores.")


class Kurtosis(_LegacyMetric):
    """Excess kurtosis of the residuals (the notebook subtracts 3, then targets 3).

    Residuals are even-powered here, so the sign convention that separates
    section 6 from section 17 for skewness makes no difference to this metric.
    """

    name: str = "Kurtosis"
    is_higher_better: bool = False
    weight: float = 0.0
    target_score = 0.0

    def calculate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_true, y_pred = _as_pair(y_true, y_pred)
        if y_true.size < 4:
            return float("nan")
        residuals = y_true - y_pred
        centered = residuals - residuals.mean()
        second = np.mean(centered**2)
        if second == 0:
            return 0.0
        fourth = np.mean(centered**4)
        return float(fourth / second**2 - 3.0)

    def calculate_from_proba(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        raise NotImplementedError("Kurtosis is not calculated from probability scores.")


class MAE(_LegacyMetric):
    name: str = "MAE"
    is_higher_better: bool = False
    weight: float = 1.0
    target_score = 0.0

    def calculate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_true, y_pred = _as_pair(y_true, y_pred)
        if y_true.size == 0:
            return 0.0
        return float(np.mean(np.abs(y_true - y_pred)))

    def calculate_from_proba(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        raise NotImplementedError("MAE is not calculated from probability scores.")


class MSE(_LegacyMetric):
    name: str = "MSE"
    is_higher_better: bool = False
    weight: float = 1.0
    target_score = 0.0

    def calculate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_true, y_pred = _as_pair(y_true, y_pred)
        if y_true.size == 0:
            return 0.0
        return float(np.mean((y_true - y_pred) ** 2))

    def calculate_from_proba(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        raise NotImplementedError("MSE is not calculated from probability scores.")


class R2Score(_LegacyMetric):
    name: str = "R2Score"
    is_higher_better: bool = True
    weight: float = 1.0
    target_score = 1.0

    def calculate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_true, y_pred = _as_pair(y_true, y_pred)
        if y_true.size == 0:
            return 0.0
        total = float(np.sum((y_true - y_true.mean()) ** 2))
        if total == 0:
            return 1.0 if np.allclose(y_true, y_pred) else 0.0
        return float(1.0 - np.sum((y_true - y_pred) ** 2) / total)

    def calculate_from_proba(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        raise NotImplementedError("R2Score is not calculated from probability scores.")


class Skewness(_LegacyMetric):
    """Skewness of the residuals, in the notebook's section-6 sign.

    The notebook defines this quantity twice, with opposite signs:

    * section 6 uses ``skew(y_true - y_pred)`` - the sign this class returns;
    * section 17 uses ``skew(y_pred - y_true)`` - the sign
      :func:`lono_libs.registry.skewness_residuals` returns.

    Both are the same number up to sign, and both targets are ``0.0``, so the
    distance that picks a winner (``|score - 0|``) is identical either way.
    """

    name: str = "Skewness"
    is_higher_better: bool = False
    weight: float = 0.0
    target_score = 0.0

    def calculate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_true, y_pred = _as_pair(y_true, y_pred)
        if y_true.size < 2:
            return float("nan")
        residuals = y_true - y_pred
        centered = residuals - residuals.mean()
        second = np.mean(centered**2)
        if second == 0:
            return 0.0
        return float(np.mean(centered**3) / second**1.5)

    def calculate_from_proba(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        raise NotImplementedError("Skewness is not calculated from probability scores.")
