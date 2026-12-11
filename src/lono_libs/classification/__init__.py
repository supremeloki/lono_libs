"""Class-based classification metrics (the 1.x API).

These classes are kept for backward compatibility.  New code should use the
registry functions in :mod:`lono_libs.metrics.classification`, which accept the
same inputs and return the same values.  Both paths are covered by the test
suite so they cannot drift apart silently.
"""

from __future__ import annotations

import sys as _sys
from types import ModuleType as _ModuleType
from typing import Any, Iterator, Tuple

import numpy as np

__all__ = [
    "Accuracy",
    "BalancedAccuracy",
    "CohensKappa",
    "ConfusionMatrix",
    "F1Score",
    "LogLoss",
    "MatthewsCorrelationCoefficient",
    "Precision",
    "Recall",
    "ROCAUC",
]


def _labels(y_pred_proba: np.ndarray) -> np.ndarray:
    return np.argmax(y_pred_proba, axis=1)


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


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


def _per_class_counts(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Iterator[Tuple[Any, float, float, float, float]]:
    classes = np.union1d(np.unique(y_true), np.unique(y_pred))
    for label in classes:
        tp = float(np.sum((y_true == label) & (y_pred == label)))
        fp = float(np.sum((y_true != label) & (y_pred == label)))
        fn = float(np.sum((y_true == label) & (y_pred != label)))
        yield label, tp, fp, fn, float(np.sum(y_true == label))


def _weighted_average(y_true: np.ndarray, y_pred: np.ndarray, kind: str) -> float:
    scores, weights = [], []
    for _, tp, fp, fn, support in _per_class_counts(y_true, y_pred):
        if kind == "precision":
            score = _safe_div(tp, tp + fp)
        elif kind == "recall":
            score = _safe_div(tp, tp + fn)
        else:
            precision = _safe_div(tp, tp + fp)
            recall = _safe_div(tp, tp + fn)
            score = _safe_div(2 * precision * recall, precision + recall)
        scores.append(score)
        weights.append(support)
    total = sum(weights)
    if total == 0:
        return 0.0
    return float(np.dot(scores, weights) / total)


class Accuracy(_LegacyMetric):
    name: str = "Accuracy"
    is_higher_better: bool = True
    weight: float = 0.0
    target_score = None

    def calculate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        if y_true.size == 0:
            return 0.0
        return float(np.mean(y_true == y_pred))

    def calculate_from_proba(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        return self.calculate(y_true, _labels(np.asarray(y_pred_proba)))


class BalancedAccuracy(_LegacyMetric):
    name: str = "BalancedAccuracy"
    is_higher_better: bool = True
    weight: float = 0.0
    target_score = None

    def calculate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        if y_true.size == 0:
            return 0.0
        recalls = []
        for label in np.unique(y_true):
            mask = y_true == label
            recalls.append(np.mean(y_pred[mask] == label))
        return float(np.mean(recalls))

    def calculate_from_proba(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        return self.calculate(y_true, _labels(np.asarray(y_pred_proba)))


class CohensKappa(_LegacyMetric):
    name: str = "CohensKappa"
    is_higher_better: bool = True
    weight: float = 0.0
    target_score = None

    def calculate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        if y_true.size == 0:
            return 0.0
        labels = np.union1d(np.unique(y_true), np.unique(y_pred))
        index = {label: position for position, label in enumerate(labels)}
        table = np.zeros((labels.size, labels.size), dtype=float)
        for truth, prediction in zip(y_true, y_pred):
            table[index[truth], index[prediction]] += 1.0
        total = table.sum()
        if total == 0:
            return 0.0
        observed = np.trace(table) / total
        expected = float(np.sum(table.sum(axis=1) * table.sum(axis=0))) / (total * total)
        if np.isclose(expected, 1.0):
            return 1.0 if np.isclose(observed, 1.0) else 0.0
        return float((observed - expected) / (1.0 - expected))

    def calculate_from_proba(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        return self.calculate(y_true, _labels(np.asarray(y_pred_proba)))


class ConfusionMatrix(_LegacyMetric):
    name: str = "ConfusionMatrix"
    is_higher_better: bool = False
    weight: float = 0.0
    target_score = None

    def calculate(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        if y_true.size == 0:
            return np.array([])
        labels = np.union1d(np.unique(y_true), np.unique(y_pred))
        index = {label: position for position, label in enumerate(labels)}
        table = np.zeros((labels.size, labels.size), dtype=int)
        for truth, prediction in zip(y_true, y_pred):
            table[index[truth], index[prediction]] += 1
        return table

    def calculate_from_proba(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> np.ndarray:
        return self.calculate(y_true, _labels(np.asarray(y_pred_proba)))


class F1Score(_LegacyMetric):
    name: str = "F1Score"
    is_higher_better: bool = True
    weight: float = 0.0
    target_score = None

    def calculate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        average: str = "weighted",
        pos_label: Any = 1,
    ) -> float:
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        if y_true.size == 0:
            return 0.0
        if average == "binary":
            tp = float(np.sum((y_true == pos_label) & (y_pred == pos_label)))
            fp = float(np.sum((y_true != pos_label) & (y_pred == pos_label)))
            fn = float(np.sum((y_true == pos_label) & (y_pred != pos_label)))
            precision = _safe_div(tp, tp + fp)
            recall = _safe_div(tp, tp + fn)
            return _safe_div(2 * precision * recall, precision + recall)
        if average == "micro":
            labels = np.union1d(np.unique(y_true), np.unique(y_pred))
            tp = sum(float(np.sum((y_true == label) & (y_pred == label))) for label in labels)
            fp = sum(float(np.sum((y_true != label) & (y_pred == label))) for label in labels)
            fn = sum(float(np.sum((y_true == label) & (y_pred != label))) for label in labels)
            precision = _safe_div(tp, tp + fp)
            recall = _safe_div(tp, tp + fn)
            return _safe_div(2 * precision * recall, precision + recall)
        if average == "macro":
            scores = []
            for label, tp, fp, fn, _ in _per_class_counts(y_true, y_pred):
                precision = _safe_div(tp, tp + fp)
                recall = _safe_div(tp, tp + fn)
                scores.append(_safe_div(2 * precision * recall, precision + recall))
            return float(np.mean(scores)) if scores else 0.0
        if average == "weighted":
            scores, weights = [], []
            for _, tp, fp, fn, support in _per_class_counts(y_true, y_pred):
                precision = _safe_div(tp, tp + fp)
                recall = _safe_div(tp, tp + fn)
                scores.append(_safe_div(2 * precision * recall, precision + recall))
                weights.append(support)
            total = sum(weights)
            return float(np.dot(scores, weights) / total) if total else 0.0
        raise ValueError(f"unsupported average {average!r}")

    def calculate_from_proba(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        return self.calculate(y_true, _labels(np.asarray(y_pred_proba)))


class LogLoss(_LegacyMetric):
    name: str = "LogLoss"
    is_higher_better: bool = False
    weight: float = 0.0
    target_score = 0.0

    def calculate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        raise NotImplementedError("LogLoss requires probability scores (y_pred_proba).")

    def calculate_from_proba(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        y_true = np.asarray(y_true)
        proba = np.asarray(y_pred_proba, dtype=float)
        if y_true.size == 0:
            return 0.0
        if proba.ndim == 1:
            proba = np.column_stack([1.0 - proba, proba])
        proba = np.clip(proba, 1e-15, 1.0 - 1e-15)
        labels = np.unique(y_true)
        if labels.size <= 2:
            positive = proba[:, -1] if proba.shape[1] == 2 else proba[:, 1]
            binary = (y_true == labels.max()).astype(float)
            chosen = np.where(binary == 1.0, positive, 1.0 - positive)
            return float(-np.mean(np.log(chosen)))
        index = {label: position for position, label in enumerate(labels)}
        chosen = np.array([proba[i, index[value]] for i, value in enumerate(y_true)])
        return float(-np.mean(np.log(chosen)))


class MatthewsCorrelationCoefficient(_LegacyMetric):
    name: str = "MatthewsCorrelationCoefficient"
    is_higher_better: bool = True
    weight: float = 0.0
    target_score = 1.0

    def calculate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        # General (multiclass included) formula used by scikit-learn:
        # (trace(C) * n - sum(p_k * t_k)) / sqrt((n^2 - sum(p_k^2)) * (n^2 - sum(t_k^2)))
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        if y_true.size == 0:
            return 0.0
        labels = np.union1d(np.unique(y_true), np.unique(y_pred))
        index = {label: position for position, label in enumerate(labels)}
        table = np.zeros((labels.size, labels.size), dtype=float)
        for truth, prediction in zip(y_true, y_pred):
            table[index[truth], index[prediction]] += 1.0
        total = table.sum()
        if total == 0:
            return 0.0
        true_counts = table.sum(axis=1)
        pred_counts = table.sum(axis=0)
        covariance = np.trace(table) * total - float(np.dot(true_counts, pred_counts))
        denominator = np.sqrt(
            max(total**2 - float(np.dot(pred_counts, pred_counts)), 0.0)
            * max(total**2 - float(np.dot(true_counts, true_counts)), 0.0)
        )
        if denominator == 0:
            return 0.0
        return float(covariance / denominator)

    def calculate_from_proba(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        return self.calculate(y_true, _labels(np.asarray(y_pred_proba)))


class Precision(_LegacyMetric):
    name: str = "Precision"
    is_higher_better: bool = True
    weight: float = 0.0
    target_score = 1.0

    def calculate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        average: str = "weighted",
        pos_label: Any = 1,
    ) -> float:
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        if y_true.size == 0:
            return 0.0
        if average == "binary":
            tp = float(np.sum((y_true == pos_label) & (y_pred == pos_label)))
            fp = float(np.sum((y_true != pos_label) & (y_pred == pos_label)))
            return _safe_div(tp, tp + fp)
        if average == "macro":
            values = [
                _safe_div(tp, tp + fp) for _, tp, fp, _, _ in _per_class_counts(y_true, y_pred)
            ]
            return float(np.mean(values)) if values else 0.0
        return _weighted_average(y_true, y_pred, "precision")

    def calculate_from_proba(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        return self.calculate(y_true, _labels(np.asarray(y_pred_proba)))


class Recall(_LegacyMetric):
    name: str = "Recall"
    is_higher_better: bool = True
    weight: float = 0.0
    target_score = 1.0

    def calculate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        average: str = "weighted",
        pos_label: Any = 1,
    ) -> float:
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        if y_true.size == 0:
            return 0.0
        if average == "binary":
            tp = float(np.sum((y_true == pos_label) & (y_pred == pos_label)))
            fn = float(np.sum((y_true == pos_label) & (y_pred != pos_label)))
            return _safe_div(tp, tp + fn)
        if average == "macro":
            values = [
                _safe_div(tp, tp + fn) for _, tp, _, fn, _ in _per_class_counts(y_true, y_pred)
            ]
            return float(np.mean(values)) if values else 0.0
        return _weighted_average(y_true, y_pred, "recall")

    def calculate_from_proba(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        return self.calculate(y_true, _labels(np.asarray(y_pred_proba)))


class ROCAUC(_LegacyMetric):
    name: str = "ROCAUC"
    is_higher_better: bool = True
    weight: float = 0.0
    target_score = 1.0

    def calculate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        raise NotImplementedError("ROCAUC requires probability scores (y_pred_proba).")

    def calculate_from_proba(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        y_true = np.asarray(y_true)
        proba = np.asarray(y_pred_proba, dtype=float)
        if y_true.size == 0:
            return 0.0
        if proba.ndim == 1:
            return self._auc(y_true, proba)
        labels = np.unique(y_true)
        if labels.size <= 2:
            return self._auc(y_true, proba[:, -1])
        per_class = []
        index = {label: position for position, label in enumerate(labels)}
        for label in labels:
            binary = (y_true == label).astype(int)
            if np.unique(binary).size < 2:
                continue
            per_class.append(self._auc(binary, proba[:, index[label]]))
        return float(np.mean(per_class)) if per_class else 0.0

    @staticmethod
    def _auc(y_true: np.ndarray, scores: np.ndarray) -> float:
        y_true = np.asarray(y_true).astype(int)
        if np.unique(y_true).size < 2:
            return 0.5
        order = np.argsort(scores, kind="mergesort")
        ranks = np.empty(len(scores), dtype=float)
        sorted_scores = scores[order]
        position = 0
        while position < len(scores):
            end = position
            while end + 1 < len(scores) and sorted_scores[end + 1] == sorted_scores[position]:
                end += 1
            ranks[order[position : end + 1]] = (position + end) / 2.0 + 1.0
            position = end + 1
        positives = y_true.sum()
        negatives = len(y_true) - positives
        if positives == 0 or negatives == 0:
            return 0.5
        return float(
            (ranks[y_true == 1].sum() - positives * (positives + 1) / 2.0) / (positives * negatives)
        )


# ---------------------------------------------------------------------------
# The 1.x import path `lono_libs.classification.LogLoss` is a module, while
# `from lono_libs.classification import LogLoss` is the class. Importing the
# module makes Python bind the module onto this package and shadow the class,
# after which the second form silently returns a module. Refusing that one
# assignment keeps both 1.x import styles alive at the same time.
# ---------------------------------------------------------------------------
class _LegacyPackage(_sys.modules[__name__].__class__):  # type: ignore[misc]
    def __setattr__(self, name: str, value: object) -> None:
        if name == "LogLoss" and isinstance(value, _ModuleType) and "LogLoss" in self.__dict__:
            return
        super().__setattr__(name, value)


_sys.modules[__name__].__class__ = _LegacyPackage
