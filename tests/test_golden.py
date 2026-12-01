"""Golden tests: our metrics agree with the reference implementations."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats
from sklearn import metrics as skm

import lono_libs as lono

from ._fixtures import binaryClass, cluster_pair, regression_pair


@pytest.fixture(scope="module")
def binary():
    return binaryClass()


@pytest.fixture(scope="module")
def regression():
    return regression_pair()


def test_classification_metrics_match_sklearn(binary):
    y_true, y_pred = binary
    checks = {
        "accuracy": skm.accuracy_score,
        "precision_macro": lambda t, p: skm.precision_score(t, p, average="macro"),
        "recall_macro": lambda t, p: skm.recall_score(t, p, average="macro"),
        "f1_macro": lambda t, p: skm.f1_score(t, p, average="macro"),
        "matthews_corrcoef": skm.matthews_corrcoef,
        "cohens_kappa": skm.cohen_kappa_score,
        "hamming_loss": skm.hamming_loss,
    }
    for name, reference in checks.items():
        expected = float(reference(y_true, y_pred))
        assert float(lono.get_metric(name)(y_true, y_pred)) == pytest.approx(expected, abs=1e-9)


def test_score_metrics_match_sklearn(binary):
    y_true, _ = binary
    scores = np.array([0.1, 0.4, 0.35, 0.8, 0.9, 0.2, 0.6, 0.15])
    assert float(lono.roc_auc(y_true, scores)) == pytest.approx(
        skm.roc_auc_score(y_true, scores), abs=1e-9
    )
    assert float(lono.average_precision(y_true, scores)) == pytest.approx(
        skm.average_precision_score(y_true, scores), abs=1e-9
    )


def test_probability_metrics_match_sklearn(binary):
    y_true, _ = binary
    proba = np.column_stack(
        [
            np.array([0.9, 0.6, 0.65, 0.2, 0.1, 0.8, 0.4, 0.85]),
            np.array([0.1, 0.4, 0.35, 0.8, 0.9, 0.2, 0.6, 0.15]),
        ]
    )
    assert float(lono.log_loss(y_true, proba)) == pytest.approx(
        skm.log_loss(y_true, proba), abs=1e-9
    )
    # LONO averages the squared error over both class columns.
    assert float(lono.brier_score(y_true, proba)) == pytest.approx(
        2.0 * skm.brier_score_loss(y_true, proba[:, 1]), abs=1e-9
    )


def test_regression_metrics_match_sklearn(regression):
    y_true, y_pred = regression
    assert float(lono.mae(y_true, y_pred)) == pytest.approx(
        skm.mean_absolute_error(y_true, y_pred), abs=1e-9
    )
    assert float(lono.mse(y_true, y_pred)) == pytest.approx(
        skm.mean_squared_error(y_true, y_pred), abs=1e-9
    )
    assert float(lono.rmse(y_true, y_pred)) == pytest.approx(
        skm.root_mean_squared_error(y_true, y_pred), abs=1e-9
    )
    assert float(lono.r2_score(y_true, y_pred)) == pytest.approx(
        skm.r2_score(y_true, y_pred), abs=1e-9
    )
    assert float(lono.median_absolute_error(y_true, y_pred)) == pytest.approx(
        skm.median_absolute_error(y_true, y_pred), abs=1e-9
    )


def test_correlation_metrics_match_scipy(regression):
    y_true, y_pred = regression
    assert float(lono.pearson_correlation(y_true, y_pred)) == pytest.approx(
        stats.pearsonr(y_true, y_pred)[0], abs=1e-9
    )
    assert float(lono.spearman_correlation(y_true, y_pred)) == pytest.approx(
        stats.spearmanr(y_true, y_pred)[0], abs=1e-9
    )


def test_clustering_metrics_match_sklearn():
    X, labels = cluster_pair()
    prediction = labels.copy()
    prediction[[0, 5]] = [1, 2]
    assert float(lono.silhouette_score(X, labels)) == pytest.approx(
        skm.silhouette_score(X, labels), abs=1e-9
    )
    assert float(lono.davies_bouldin_score(X, labels)) == pytest.approx(
        skm.davies_bouldin_score(X, labels), abs=1e-9
    )
    assert float(lono.calinski_harabasz_score(X, labels)) == pytest.approx(
        skm.calinski_harabasz_score(X, labels), abs=1e-9
    )
    assert float(lono.adjusted_rand_index(labels, prediction)) == pytest.approx(
        skm.adjusted_rand_score(labels, prediction), abs=1e-9
    )
    assert float(lono.rand_index(labels, prediction)) == pytest.approx(
        skm.rand_score(labels, prediction), abs=1e-9
    )
    assert float(lono.cluster_nmi_max(labels, prediction)) == pytest.approx(
        skm.normalized_mutual_info_score(labels, prediction, average_method="max"),
        abs=1e-9,
    )


def test_distance_metrics_match_scipy():
    left = np.array([1.0, 2.0, 3.0])
    right = np.array([2.0, 4.0, 6.0])
    assert float(lono.euclidean_distance(left, right)) == pytest.approx(3.7416573867739413)
    assert float(lono.manhattan_distance(left, right)) == pytest.approx(6.0)
    assert float(lono.cosine_distance(left, right)) == pytest.approx(
        1.0 - np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right))
    )
