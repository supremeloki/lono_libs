"""The notebook's composite scorer, checked against the notebook's own maths."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.stats as st

from lono_libs.optimizer import (
    BALANCED_WEIGHTS,
    REFERENCE_VALUES,
    WEIGHT_SCHEMES,
    MetricsOptimizer,
)


def _sample(n=300, seed=7):
    rng = np.random.default_rng(seed)
    y_true = rng.normal(40, 8, n)
    y_pred = y_true + rng.normal(0, 2.5, n)
    return y_true, y_pred


def test_reference_values_match_notebook():
    assert REFERENCE_VALUES == {
        "Accuracy": 0.98,
        "Correlation": 0.98,
        "MAE": 0.01,
        "MSE": 0.01,
        "R2": 1.0,
        "Skewness": 0.0,
        "Kurtosis": 3.0,
    }


def test_seven_schemes_and_weights():
    assert len(WEIGHT_SCHEMES) == 7
    assert set(WEIGHT_SCHEMES) == {
        "Balanced",
        "Accuracy_Focus",
        "Error_Focus",
        "Distribution_Focus",
        "Correlation_Focus",
        "R2_Focus",
        "Error_Distribution",
    }
    for name, scheme in WEIGHT_SCHEMES.items():
        assert set(scheme) == set(REFERENCE_VALUES), name
        assert sum(scheme.values()) == pytest.approx(1.0), name
    assert WEIGHT_SCHEMES["Balanced"] == BALANCED_WEIGHTS


def test_calculate_metrics_matches_scipy_and_numpy():
    y_true, y_pred = _sample()
    metrics = MetricsOptimizer().calculate_metrics(y_true, y_pred, "demo")
    residuals = y_pred - y_true
    assert metrics["Model"] == "demo"
    assert metrics["Accuracy"] == pytest.approx(st.pearsonr(y_true, y_pred)[0])
    assert metrics["Correlation"] == pytest.approx(np.corrcoef(y_true, y_pred)[0, 1])
    assert metrics["MAE"] == pytest.approx(np.mean(np.abs(residuals)))
    assert metrics["MSE"] == pytest.approx(np.mean(residuals**2))
    assert metrics["R2"] == pytest.approx(
        1 - np.sum(residuals**2) / np.sum((y_true - y_true.mean()) ** 2)
    )
    # The notebook computes these on y_pred - y_true.
    assert metrics["Skewness"] == pytest.approx(st.skew(residuals))
    assert metrics["Kurtosis"] == pytest.approx(st.kurtosis(residuals))


def test_normalize_metrics_uses_one_rule_per_family():
    optimizer = MetricsOptimizer()
    raw = {
        "Model": "m",
        "Accuracy": 0.49,
        "Correlation": 0.49,
        "MAE": 0.01,
        "MSE": 0.01,
        "R2": 0.5,
        "Skewness": 0.25,
        "Kurtosis": -3.0,
    }
    normalized = optimizer.normalize_metrics(raw)
    assert normalized["Accuracy"] == pytest.approx(0.5)
    assert normalized["Correlation"] == pytest.approx(0.5)
    assert normalized["MAE"] == pytest.approx(1 / (1 + 0.01 / 0.01))
    assert normalized["MSE"] == pytest.approx(0.5)
    assert normalized["R2"] == pytest.approx(0.5)
    assert normalized["Skewness"] == pytest.approx(0.75)
    assert normalized["Kurtosis"] == pytest.approx(1 - 6.0 / 3.0)


def test_normalize_metrics_clamps_non_finite_to_zero():
    optimizer = MetricsOptimizer()
    normalized = optimizer.normalize_metrics({"Model": "m", "MAE": float("nan")})
    assert normalized["MAE"] == 0.0


def test_weighted_scores_match_hand_computation():
    optimizer = MetricsOptimizer()
    normalized = {
        "Model": "m",
        "Accuracy": 1.0,
        "Correlation": 1.0,
        "MAE": 1.0,
        "MSE": 1.0,
        "R2": 1.0,
        "Skewness": 1.0,
        "Kurtosis": 1.0,
    }
    scores = optimizer.calculate_weighted_scores(normalized)
    for scheme, weights in WEIGHT_SCHEMES.items():
        assert scores[scheme] == pytest.approx(sum(weights.values()))
    assert scores["Mean_Score"] == pytest.approx(1.0)
    assert scores["Best_Score"] == pytest.approx(1.0)


def test_evaluate_and_rank_prefers_the_closer_model():
    y_true, _ = _sample()
    optimizer = MetricsOptimizer()
    optimizer.evaluate_model(y_true, y_true, "perfect")
    optimizer.evaluate_model(y_true, y_true + 50.0, "sloppy")
    ranked = optimizer.rank()
    assert [name for name, _, _ in ranked] == ["perfect", "sloppy"]
    assert ranked[0][1] > ranked[1][1]


def test_legacy_accuracy_can_be_switched_off():
    optimizer = MetricsOptimizer(legacy_accuracy=False)
    metrics = optimizer.calculate_metrics(np.array([1, 2, 3, 4]), np.array([1, 2, 9, 4]))
    assert metrics["Accuracy"] == pytest.approx(0.75)


def test_calculate_metrics_rejects_misaligned_arrays():
    with pytest.raises(ValueError):
        MetricsOptimizer().calculate_metrics([1, 2, 3], [1, 2])


def test_plots_and_reports_do_not_raise():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    y_true, y_pred = _sample()
    optimizer = MetricsOptimizer()
    optimizer.evaluate_model(y_true, y_pred, "a")
    optimizer.evaluate_model(y_true, y_pred * 1.01, "b")
    optimizer.evaluate_model(y_true, y_pred * 1.02, "c")

    axes = optimizer.create_spider_plot(optimizer.results_list[0])
    assert axes is not None
    figure = optimizer.plot_top_models(2)
    assert figure is not None and len(figure.axes) == 2
    optimizer.print_results()
    optimizer.print_best_metrics()


def test_empty_results_are_handled():
    optimizer = MetricsOptimizer()
    assert optimizer.plot_top_models() is None
    assert optimizer.rank() == []
    optimizer.print_results()
    optimizer.print_best_metrics()
