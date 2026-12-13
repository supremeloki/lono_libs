"""Every averaging mode of the 1.x classification classes.

``lono_libs.classification`` keeps the class API that ``UnifiedRunner`` uses.
Its per-metric tests call the default ``weighted`` average only; the ``binary``,
``micro`` and ``macro`` branches, the probability entry points and the
degenerate cases were never executed.  A user who asks for ``macro`` F1 gets an
untested path today.
"""

from __future__ import annotations

import numpy as np
import pytest

from lono_libs.classification import (
    ROCAUC,
    Accuracy,
    BalancedAccuracy,
    ConfusionMatrix,
    F1Score,
    LogLoss,
    MatthewsCorrelationCoefficient,
    Precision,
    Recall,
)

TRUE = np.array([0, 1, 1, 0, 1, 2])
PRED = np.array([0, 1, 0, 1, 2, 2])
PROBA = np.array(
    [
        [0.9, 0.1, 0.0],
        [0.1, 0.8, 0.1],
        [0.2, 0.6, 0.2],
        [0.4, 0.5, 0.1],
        [0.1, 0.2, 0.7],
        [0.0, 0.2, 0.8],
    ]
)


@pytest.mark.parametrize("metric", [F1Score, Precision, Recall])
@pytest.mark.parametrize("average", ["binary", "micro", "macro", "weighted"])
def test_every_average_is_between_zero_and_one(metric, average):
    value = metric().calculate(TRUE, PRED, average=average)
    assert 0.0 <= value <= 1.0


@pytest.mark.parametrize("metric", [F1Score])
def test_an_unknown_average_is_rejected(metric):
    with pytest.raises(ValueError, match="unsupported average"):
        metric().calculate(TRUE, PRED, average="nope")


@pytest.mark.parametrize("metric", [F1Score, Precision, Recall, Accuracy])
def test_an_empty_input_scores_zero(metric):
    assert metric().calculate(np.array([]), np.array([])) == 0.0


def test_a_custom_positive_label_is_honoured():
    assert Precision().calculate([0, 2, 2], [0, 2, 0], average="binary", pos_label=2) == 1.0
    assert Recall().calculate([0, 2, 2], [0, 2, 0], average="binary", pos_label=2) == 0.5


def test_the_class_constructor_accepts_weight_and_extra_attributes():
    metric = Precision(weight=2.0, target_score=0.9, notes="custom")
    assert metric.weight == 2.0
    assert metric.target_score == 0.9
    assert metric.notes == "custom"


def test_the_probability_entry_points_agree_with_the_label_entry_points():
    labels = PROBA.argmax(axis=1)
    for metric in (
        F1Score,
        Precision,
        Recall,
        Accuracy,
        BalancedAccuracy,
        MatthewsCorrelationCoefficient,
    ):
        instance = metric()
        assert instance.calculate(TRUE, labels) == pytest.approx(
            instance.calculate_from_proba(TRUE, PROBA)
        )


def test_the_confusion_matrix_is_square_and_counts_every_row():
    table = ConfusionMatrix().calculate(TRUE, PRED)
    assert table.shape == (3, 3)
    assert table.sum() == TRUE.size
    assert ConfusionMatrix().calculate(np.array([]), np.array([])).size == 0


def test_matthews_coefficient_is_zero_when_every_prediction_is_the_same():
    assert MatthewsCorrelationCoefficient().calculate([0, 0, 0], [0, 0, 0]) == 0.0
    assert MatthewsCorrelationCoefficient().calculate(np.array([]), np.array([])) == 0.0


def test_log_loss_accepts_a_one_dimensional_score_vector():
    loss = LogLoss().calculate_from_proba([0, 1, 1], [0.1, 0.9, 0.8])
    assert loss == pytest.approx(0.14462, abs=1e-4)


def test_log_loss_accepts_a_multiclass_matrix():
    loss = LogLoss().calculate_from_proba(TRUE, PROBA)
    assert loss > 0.0


def test_log_loss_refuses_a_hard_label_prediction():
    with pytest.raises(NotImplementedError):
        LogLoss().calculate(TRUE, PRED)
    with pytest.raises(NotImplementedError):
        ROCAUC().calculate(TRUE, PRED)


def test_log_loss_of_an_empty_input_is_zero():
    assert LogLoss().calculate_from_proba(np.array([]), np.array([[]])) == 0.0
    assert ROCAUC().calculate_from_proba(np.array([]), np.array([[]])) == 0.0


def test_roc_auc_reads_a_score_vector_and_a_two_column_matrix():
    assert ROCAUC().calculate_from_proba([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]) == 1.0
    matrix = [[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]]
    assert ROCAUC().calculate_from_proba([0, 1, 0, 1], matrix) == 1.0


def test_roc_auc_averages_over_classes_and_skips_a_missing_one():
    value = ROCAUC().calculate_from_proba(TRUE, PROBA)
    assert 0.0 < value <= 1.0


def test_roc_auc_of_one_class_is_a_half():
    assert ROCAUC().calculate_from_proba([1, 1, 1], [[0.1, 0.9]] * 3) == 0.5
