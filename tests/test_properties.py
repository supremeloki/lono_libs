"""Metamorphic properties that must hold for every metric in a family.

The reference values in ``_references.py`` pin one number per metric.  This
module checks the *shape* of the functions instead: a distance is symmetric and
zero on identical inputs, a bounded score stays inside its range, a
classification score ignores the order of the rows, and rescaling a prediction
does not change a correlation.  A copy-paste error that keeps one fixture green
usually breaks one of these.
"""

from __future__ import annotations

import numpy as np
import pytest

import lono_libs

RNG = np.random.default_rng(20261210)

SYMMETRIC_DISTANCES = [
    "euclidean_distance",
    "manhattan_distance",
    "chebyshev_distance",
    "canberra_distance",
    "bray_curtis_distance",
    "cosine_distance",
    "jaccard_numeric_distance",
    "dice_numeric_distance",
    "sorensen_numeric_distance",
    "spearman_distance",
    "kendall_distance",
    "correlation_distance",
    "hellinger_distance",
    "jeffreys_divergence",
]

ZERO_ON_IDENTICAL = [
    "euclidean_distance",
    "manhattan_distance",
    "chebyshev_distance",
    "canberra_distance",
    "cosine_distance",
    "jaccard_numeric_distance",
]

TRIANGLE = ["euclidean_distance", "manhattan_distance", "chebyshev_distance", "canberra_distance"]

BOUNDED = [
    "accuracy",
    "balanced_accuracy",
    "f1_score",
    "f1_macro",
    "jaccard_score",
    "dice_score",
    "matthews_corrcoef",
]


def _positive(n: int = 40) -> tuple[np.ndarray, np.ndarray]:
    a = RNG.gamma(2.0, 1.0, n) + 0.05
    b = RNG.gamma(2.0, 1.0, n) + 0.05
    return a, b


def _labels(n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    truth = RNG.integers(0, 4, n)
    prediction = truth.copy()
    changed = RNG.choice(n, n // 4, replace=False)
    prediction[changed] = RNG.integers(0, 4, changed.size)
    return truth, prediction


@pytest.mark.parametrize("name", SYMMETRIC_DISTANCES)
def test_a_distance_is_symmetric(name: str) -> None:
    a, b = _positive()
    metric = lono_libs.get_metric(name)
    assert float(metric(a, b)) == pytest.approx(float(metric(b, a)), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("name", ZERO_ON_IDENTICAL)
def test_a_distance_is_zero_on_identical_inputs(name: str) -> None:
    a, _ = _positive()
    assert float(lono_libs.get_metric(name)(a, a)) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("name", TRIANGLE)
def test_a_distance_obeys_the_triangle_inequality(name: str) -> None:
    a, b = _positive(6)
    c = RNG.gamma(2.0, 1.0, 6) + 0.05
    metric = lono_libs.get_metric(name)
    assert float(metric(a, c)) <= float(metric(a, b)) + float(metric(b, c)) + 1e-9


@pytest.mark.parametrize("name", BOUNDED)
def test_a_bounded_score_stays_inside_its_range(name: str) -> None:
    truth, prediction = _labels()
    value = float(lono_libs.get_metric(name)(truth, prediction))
    assert -1.0 - 1e-9 <= value <= 1.0 + 1e-9


@pytest.mark.parametrize(
    "name",
    ["mae", "mse", "rmse", "pearson_correlation", "spearman_correlation"],
)
def test_a_mean_based_metric_ignores_row_duplication(name: str) -> None:
    a, b = _positive(20)
    metric = lono_libs.get_metric(name)
    once = float(metric(a, b))
    twice = float(metric(np.r_[a, a], np.r_[b, b]))
    assert twice == pytest.approx(once, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("name", ["accuracy", "f1_score", "cohens_kappa", "matthews_corrcoef"])
def test_a_classification_score_ignores_row_order(name: str) -> None:
    truth, prediction = _labels()
    metric = lono_libs.get_metric(name)
    order = RNG.permutation(truth.size)
    assert float(metric(truth, prediction)) == pytest.approx(
        float(metric(truth[order], prediction[order])), rel=1e-9, abs=1e-12
    )


@pytest.mark.parametrize("name", ["pearson_correlation", "spearman_correlation"])
def test_a_correlation_ignores_positive_rescaling(name: str) -> None:
    a, b = _positive()
    metric = lono_libs.get_metric(name)
    assert float(metric(a, b * 3.0)) == pytest.approx(float(metric(a, b)), rel=1e-9, abs=1e-12)


def test_an_absolute_error_doubles_when_every_residual_doubles() -> None:
    a, b = _positive()
    baseline = float(lono_libs.get_metric("mae")(a, b))
    doubled = float(lono_libs.get_metric("mae")(a, a + 2.0 * (b - a)))
    assert doubled == pytest.approx(2.0 * baseline, rel=1e-9, abs=1e-12)


def test_a_perfect_prediction_is_the_best_regression_score() -> None:
    a, _ = _positive()
    assert float(lono_libs.get_metric("r2_score")(a, a)) == pytest.approx(1.0, rel=1e-12)


def test_a_perfect_prediction_has_zero_log_loss() -> None:
    truth = RNG.integers(0, 3, 60)
    probability = np.eye(3)[truth]
    value = float(lono_libs.get_metric("log_loss")(truth, probability))
    assert value == pytest.approx(0.0, abs=1e-12)


def test_a_uniform_prediction_is_the_worst_log_loss() -> None:
    truth = RNG.integers(0, 3, 60)
    uniform = np.full((60, 3), 1.0 / 3.0)
    value = float(lono_libs.get_metric("log_loss")(truth, uniform))
    assert value == pytest.approx(np.log(3.0), rel=1e-9)


def test_entropy_is_maximal_for_a_uniform_histogram() -> None:
    values = np.tile(np.arange(5), 20)
    value = float(lono_libs.get_metric("shannon_entropy")(values, values))
    assert value == pytest.approx(np.log2(5.0), rel=1e-9)


def test_mutual_information_is_symmetric() -> None:
    a = RNG.integers(0, 5, 200)
    b = RNG.integers(0, 5, 200)
    metric = lono_libs.get_metric("mutual_information")
    assert float(metric(a, b)) == pytest.approx(float(metric(b, a)), rel=1e-9, abs=1e-12)


def test_information_gain_never_exceeds_label_entropy() -> None:
    labels = RNG.integers(0, 4, 300)
    prediction = labels.copy()
    changed = RNG.choice(300, 90, replace=False)
    prediction[changed] = RNG.integers(0, 4, 90)
    gain = float(lono_libs.get_metric("information_gain")(labels, prediction))
    entropy = float(lono_libs.get_metric("shannon_entropy")(labels, labels))
    assert 0.0 <= gain <= entropy + 1e-9


@pytest.mark.parametrize("name", ["accuracy", "balanced_accuracy"])
def test_a_classification_score_is_invariant_to_label_names(name: str) -> None:
    truth, prediction = _labels()
    metric = lono_libs.get_metric(name)
    baseline = float(metric(truth, prediction))
    assert float(metric(truth + 100, prediction + 100)) == pytest.approx(
        baseline, rel=1e-9, abs=1e-12
    )


# ---------------------------------------------------------------------------
# Agreement: the family where a coefficient can be exactly wrong and still look
# plausible.  Several of these properties failed before the audit: Krippendorff
# returned 0 for perfect agreement, AC2 returned -0.66, Cronbach was hard-wired
# to 0, and Randolph ignored two of four raters.
# ---------------------------------------------------------------------------
def _perfect_ratings() -> np.ndarray:
    values = np.array([0, 1, 2, 3, 4] * 8)
    return np.tile(values[:, None], (1, 4))


def _perfect_binary() -> np.ndarray:
    return np.tile(np.array([0, 1] * 20)[:, None], (1, 4))


PERFECT_AGREEMENT = [
    "cohen_kappa_raters",
    "weighted_kappa_linear",
    "weighted_kappa_quadratic",
    "weighted_kappa_ratio",
    "kappa_weight_p3",
    "kappa_weight_p4",
    "kappa_weight_p5",
    "kappa_weight_p6",
    "pabak",
    "scotts_pi",
    "fleiss_kappa",
    "randolph_kappa",
    "brennan_prediger",
    "conger_kappa",
    "gwet_ac1",
    "gwet_ac2",
    "observed_agreement",
    "percent_agreement",
    "icc_1_1",
    "icc_1_k",
    "icc_2_1",
    "icc_2_k",
    "icc_3_1",
    "icc_3_k",
    "icc_absolute_agreement",
    "icc_consistency",
    "krippendorff_alpha_nominal",
    "krippendorff_alpha_ordinal",
    "krippendorff_alpha_interval",
    "krippendorff_alpha_ratio",
    "krippendorff_alpha_binary",
    "cronbach_alpha",
    "cronbach_alpha_standardized",
    "guttman_split_half",
    "spearman_brown",
    "split_half_odd_even",
    "split_half_first_last",
    "reliability_index",
    "mcdonald_omega",
    "rho_agreement",
]


@pytest.mark.parametrize("name", PERFECT_AGREEMENT)
def test_perfect_agreement_scores_exactly_one(name: str) -> None:
    ratings = _perfect_ratings()
    assert float(lono_libs.get_metric(name)(ratings, ratings)) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("name", ["kr20", "kr21"])
def test_perfect_agreement_on_binary_items_scores_exactly_one(name: str) -> None:
    ratings = _perfect_binary()
    assert float(lono_libs.get_metric(name)(ratings, ratings)) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize(
    "name",
    [
        "conger_kappa",
        "scotts_pi",
        "fleiss_kappa",
        "randolph_kappa",
        "brennan_prediger",
        "gwet_ac1",
        "gwet_ac2",
        "observed_agreement",
        "krippendorff_alpha_nominal",
        "icc_2_1",
        "cronbach_alpha",
        "mcdonald_omega",
    ],
)
def test_an_agreement_coefficient_ignores_rater_order(name: str) -> None:
    ratings = np.random.default_rng(11).integers(0, 5, size=(40, 4))
    metric = lono_libs.get_metric(name)
    baseline = float(metric(ratings, ratings))
    order = [2, 0, 3, 1]
    assert float(metric(ratings[:, order], ratings[:, order])) == pytest.approx(
        baseline, rel=1e-9, abs=1e-12
    )


@pytest.mark.parametrize(
    "name",
    ["cohen_kappa_raters", "weighted_kappa_linear", "weighted_kappa_quadratic"],
)
def test_a_kappa_stays_inside_its_range(name: str) -> None:
    ratings = np.random.default_rng(12).integers(0, 5, size=(40, 4))
    assert -1.0 - 1e-9 <= float(lono_libs.get_metric(name)(ratings, ratings)) <= 1.0 + 1e-9


def test_cronbach_alpha_is_one_for_four_identical_items() -> None:
    item = np.random.default_rng(13).normal(size=60)
    ratings = np.tile(item[:, None], (1, 4))
    assert float(lono_libs.get_metric("cronbach_alpha")(ratings, ratings)) == pytest.approx(
        1.0, abs=1e-9
    )


def test_a_reliability_coefficient_cannot_be_zero_for_correlated_items() -> None:
    # The old alpha divided by zero and returned 0.0 for every input, which made
    # the SEM, the error variance and both separation indices meaningless.
    rng = np.random.default_rng(14)
    common = rng.normal(size=80)
    ratings = common[:, None] + rng.normal(scale=0.5, size=(80, 4))
    alpha = float(lono_libs.get_metric("cronbach_alpha")(ratings, ratings))
    assert 0.5 < alpha <= 1.0 + 1e-12
    error = float(lono_libs.get_metric("error_variance")(ratings, ratings))
    total = float(lono_libs.get_metric("total_score_variance")(ratings, ratings))
    assert 0.0 < error < total


# ---------------------------------------------------------------------------
# Information: cross-checks between coefficients that must be the same number.
# `uncertainty_coefficient` read 0.5144 instead of MI / H(Y) = 0.5119 because it
# subtracted H(X | Y) instead of H(Y | X); the identity below is what exposed it.
# ---------------------------------------------------------------------------
def _two_symbols():
    rng = np.random.default_rng(15)
    a = rng.integers(0, 5, size=120)
    b = a.copy()
    changed = rng.choice(120, 30, replace=False)
    b[changed] = rng.integers(0, 5, size=30)
    return a, b


def test_uncertainty_coefficient_is_mutual_information_over_label_entropy() -> None:
    a, b = _two_symbols()
    mi = float(lono_libs.get_metric("mutual_information")(a, b))
    hb = float(lono_libs.get_metric("shannon_entropy")(b, b))
    got = float(lono_libs.get_metric("uncertainty_coefficient")(a, b))
    assert got == pytest.approx(mi / hb, rel=1e-12, abs=1e-12)


def test_a_divergence_from_a_distribution_to_itself_is_zero() -> None:
    a, _ = _two_symbols()
    for name in ("kl_divergence", "jensen_shannon_divergence", "info_total_variation"):
        assert float(lono_libs.get_metric(name)(a, a)) == pytest.approx(0.0, abs=1e-12)


def test_entropy_ignores_the_names_of_the_symbols() -> None:
    a, _ = _two_symbols()
    metric = lono_libs.get_metric("shannon_entropy")
    assert float(metric(a, a)) == pytest.approx(float(metric(a * 7 + 3, a)), rel=1e-12, abs=1e-12)
