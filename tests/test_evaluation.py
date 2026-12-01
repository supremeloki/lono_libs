"""Tests for the registry-driven evaluation helpers."""

from __future__ import annotations

import numpy as np
import pytest

import lono_libs as lono
from lono_libs.evaluation import Evaluator, compare, detect_task, evaluate

from ._fixtures import binaryClass, regression_pair


def test_detect_task_classification():
    y_true, y_pred = binaryClass()
    assert detect_task(y_true, y_pred) == "classification"


def test_detect_task_probability():
    y_true = np.array([0, 1, 1, 0])
    proba = np.array([[0.9, 0.1], [0.2, 0.8], [0.1, 0.9], [0.8, 0.2]])
    assert detect_task(y_true, proba) == "probability"


def test_detect_task_regression():
    y_true, y_pred = regression_pair()
    assert detect_task(y_true, y_pred) == "regression"


def test_evaluate_default_classification_metrics():
    y_true, y_pred = binaryClass()
    result = evaluate(y_true, y_pred)
    assert result["accuracy"] == pytest.approx(0.625)
    assert "f1_macro" in result
    assert all(np.isfinite(value) for value in result.values())


def test_evaluate_explicit_metrics():
    y_true, y_pred = binaryClass()
    result = lono.evaluate(y_true, y_pred, metrics=["accuracy", "hamming_loss"])
    assert set(result) == {"accuracy", "hamming_loss"}


def test_evaluate_ignores_failures_by_default():
    y_true, y_pred = binaryClass()
    result = Evaluator(ignore_errors=True).evaluate(
        y_true, y_pred, metrics=["accuracy", "not_a_metric"]
    )
    assert "accuracy" in result
    assert "not_a_metric" not in result


def test_evaluate_raises_when_requested():
    y_true, y_pred = binaryClass()
    with pytest.raises(RuntimeError):
        Evaluator(ignore_errors=False).evaluate(y_true, y_pred, metrics=["not_a_metric"])


def test_compare_returns_metric_results():
    y_true, y_pred = binaryClass()
    results = compare(y_true, y_pred, metrics=["accuracy", "cohens_kappa"])
    assert [item.name for item in results] == ["accuracy", "cohens_kappa"]
    assert results[0].category == "classification"
    assert results[0].higher_is_better is True


def test_default_metric_sets_are_valid():
    from lono_libs.evaluation.evaluator import DEFAULT_METRICS

    for task, names in DEFAULT_METRICS.items():
        for name in names:
            assert lono.has_metric(name), f"{task}: {name} is not registered"
