"""A second layer of metamorphic laws, one section per family.

``tests/test_properties.py`` checks the coarse shape of the catalog: symmetry,
boundedness, label invariance.  This module goes after the *unit* laws and the
cross-metric identities that a copy-paste error or a swapped argument breaks
while every pinned reference value stays green.  Each test names the law it
checks, so a failure reads as a statement about the metric, not about the test.

The fixtures come from ``tests/_fixtures.py``: the same arrays the contract test
uses, which keeps every law on an input the catalog already declares it accepts.
"""

from __future__ import annotations

import numpy as np
import pytest

import lono_libs
from tests._fixtures import fixture

G = lono_libs.get_metric
RNG = np.random.default_rng(20261213)


def _close(a: float, b: float, rel: float = 1e-9) -> bool:
    return bool(np.isclose(float(a), float(b), rtol=rel, atol=1e-12))


def _vectors() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b = fixture("vectors")
    return a, b, RNG.gamma(2.0, 1.0, a.size) + 0.1


def _continuous() -> tuple[np.ndarray, np.ndarray]:
    return fixture("continuous")


def _labels() -> tuple[np.ndarray, np.ndarray]:
    return fixture("labels")


# ---------------------------------------------------------------------------
# Distance: unit laws.  A distance that is not one-homogeneous silently changes
# meaning when the caller rescales the data, and one that is not translation
# invariant is measuring the offset, not the difference.
# ---------------------------------------------------------------------------
SYMMETRIC_DISTANCES = [
    "squared_euclidean_distance",
    "minkowski_p3",
    "minkowski_p4",
    "minkowski_p5",
    "normalized_euclidean",
    "angular_distance",
    "hassanat_distance",
    "lorentzian_distance",
    "penrose_distance",
    "clark_distance",
    "additive_symmetric_distance",
    "intersection_distance",
    "motyka_distance",
    "ruzicka_distance",
    "wave_hedges_distance",
    "chi_square_distance",
    "dice_set_distance",
    "jaccard_set_distance",
    "cosine_set_distance",
    "overlap_set_distance",
    "sorensen_set_distance",
    "tanimoto_set_distance",
    "ochiai_set_distance",
    "kulczynski_set_distance",
    "russell_rao_set_distance",
    "sokal_sneath_set_distance",
    "mountford_set_distance",
    "driver_kroeber_set_distance",
    "braun_blanquet_set_distance",
    "baroni_urbani_buser_set_distance",
    "bhattacharyya_distance",
    "matusita_distance",
    "fidelity_distance",
    "harmonic_euclidean",
    "geometric_euclidean",
    "lancaster_distance",
    "soergel_distance",
]

ZERO_ON_IDENTICAL = [
    "squared_euclidean_distance",
    "minkowski_p3",
    "minkowski_p4",
    "minkowski_p5",
    "normalized_euclidean",
    "angular_distance",
    "hassanat_distance",
    "lorentzian_distance",
    "penrose_distance",
    "clark_distance",
    "additive_symmetric_distance",
    "intersection_distance",
    "ruzicka_distance",
    "wave_hedges_distance",
    "chi_square_distance",
    "dice_set_distance",
    "jaccard_set_distance",
    "cosine_set_distance",
    "overlap_set_distance",
    "sorensen_set_distance",
    "tanimoto_set_distance",
    "ochiai_set_distance",
    "kulczynski_set_distance",
    "sokal_sneath_set_distance",
    "driver_kroeber_set_distance",
    "braun_blanquet_set_distance",
    "baroni_urbani_buser_set_distance",
    "bhattacharyya_distance",
    "matusita_distance",
    "fidelity_distance",
    "harmonic_euclidean",
    "lancaster_distance",
    "soergel_distance",
]

ONE_HOMOGENEOUS = [
    "euclidean_distance",
    "manhattan_distance",
    "chebyshev_distance",
    "minkowski_p3",
    "minkowski_p4",
]

TRANSLATION_INVARIANT = [
    "euclidean_distance",
    "manhattan_distance",
    "chebyshev_distance",
    "squared_euclidean_distance",
    "minkowski_p3",
    "minkowski_p4",
    "normalized_euclidean",
]


@pytest.mark.parametrize("name", SYMMETRIC_DISTANCES)
def test_the_remaining_distance_is_symmetric(name: str) -> None:
    a, b, _ = _vectors()
    assert _close(G(name)(a, b), G(name)(b, a))


@pytest.mark.parametrize("name", ZERO_ON_IDENTICAL)
def test_a_symmetric_distance_is_zero_on_identical_vectors(name: str) -> None:
    a, _, _ = _vectors()
    assert float(G(name)(a, a)) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("name", ONE_HOMOGENEOUS)
def test_a_distance_is_one_homogeneous(name: str) -> None:
    a, b, _ = _vectors()
    assert _close(G(name)(3.0 * a, 3.0 * b), 3.0 * G(name)(a, b))


def test_squared_euclidean_is_two_homogeneous() -> None:
    a, b, _ = _vectors()
    assert _close(
        G("squared_euclidean_distance")(3.0 * a, 3.0 * b),
        9.0 * G("squared_euclidean_distance")(a, b),
    )


@pytest.mark.parametrize("name", TRANSLATION_INVARIANT)
def test_a_translation_leaves_a_distance_unchanged(name: str) -> None:
    a, b, _ = _vectors()
    assert _close(G(name)(a + 5.0, b + 5.0), G(name)(a, b))


@pytest.mark.parametrize(
    "name",
    [
        "euclidean_distance",
        "manhattan_distance",
        "chebyshev_distance",
        "cosine_distance",
        "gower_distance",
    ],
)
def test_a_coordinate_permutation_leaves_a_distance_unchanged(name: str) -> None:
    a, b, _ = _vectors()
    order = RNG.permutation(a.size)
    assert _close(G(name)(a[order], b[order]), G(name)(a, b))


def test_the_l1_norm_bounds_the_l2_norm_bounds_the_linf_norm() -> None:
    a, b, _ = _vectors()
    chebyshev = G("chebyshev_distance")(a, b)
    euclid = G("euclidean_distance")(a, b)
    manhattan = G("manhattan_distance")(a, b)
    assert chebyshev <= euclid + 1e-12 <= manhattan + 1e-12


# ---------------------------------------------------------------------------
# Regression: ties between a metric and its defining statistic.  If the RMSE
# and the MSE disagree, one of them is not the square root of the other.
# ---------------------------------------------------------------------------
def test_rmse_is_the_square_root_of_mse() -> None:
    y, yhat = _continuous()
    assert _close(G("rmse")(y, yhat), np.sqrt(G("mse")(y, yhat)))


def test_rmsle_is_the_square_root_of_msle() -> None:
    y, yhat = _continuous()
    assert _close(G("rmsle")(y, yhat), np.sqrt(G("msle")(y, yhat)))


@pytest.mark.parametrize("name", ["mae", "mse", "rmse", "median_absolute_error"])
def test_an_error_is_symmetric_in_its_two_arguments(name: str) -> None:
    y, yhat = _continuous()
    assert _close(G(name)(y, yhat), G(name)(yhat, y))


def test_a_bias_error_is_antisymmetric() -> None:
    y, yhat = _continuous()
    assert _close(G("mean_bias_error")(y, yhat), -G("mean_bias_error")(yhat, y))


def test_pearson_correlation_is_symmetric() -> None:
    y, yhat = _continuous()
    assert _close(G("pearson_correlation")(y, yhat), G("pearson_correlation")(yhat, y))


def test_spearman_is_pearson_on_ranks() -> None:
    y, yhat = _continuous()
    ranks = (np.argsort(np.argsort(y)), np.argsort(np.argsort(yhat)))
    assert _close(G("spearman_correlation")(y, yhat), G("pearson_correlation")(*ranks), rel=1e-9)


def test_the_sample_standard_deviation_squares_to_the_sample_variance() -> None:
    y, _ = _continuous()
    assert _close(G("std_sample")(y, y) ** 2, G("variance_sample")(y, y))


def test_the_population_variance_is_the_sample_variance_times_one_minus_inverse_n() -> None:
    y, _ = _continuous()
    n = y.size
    assert _close(G("variance_population")(y, y), G("variance_sample")(y, y) * (n - 1) / n)


def test_skewness_flips_sign_when_every_value_flips_sign() -> None:
    y, _ = _continuous()
    assert _close(G("skewness")(y, y), -G("skewness")(-y, -y))


@pytest.mark.parametrize("name", ["kurtosis", "excess_kurtosis", "iqr", "mean_absolute_deviation"])
def test_a_shape_statistic_ignores_a_location_shift(name: str) -> None:
    y, _ = _continuous()
    assert _close(G(name)(y, y), G(name)(y + 10.0, y + 10.0))


def test_the_coefficient_of_variation_ignores_positive_scaling() -> None:
    y, _ = _continuous()
    assert _close(
        G("coefficient_of_variation")(y, y), G("coefficient_of_variation")(4.0 * y, 4.0 * y)
    )


@pytest.mark.parametrize("name", ["huber_loss_delta_5_0", "huber_loss_delta_10_0"])
def test_a_huber_loss_with_a_wide_delta_is_half_the_squared_error(name: str) -> None:
    y, yhat = _continuous()
    assert _close(G(name)(y, yhat), 0.5 * G("mse")(y, yhat))


def test_the_median_pinball_loss_is_half_the_absolute_error() -> None:
    y, yhat = _continuous()
    assert _close(G("pinball_loss_q0_5")(y, yhat), 0.5 * G("mae")(y, yhat))


def test_an_epsilon_insensitive_loss_sits_below_the_absolute_error_and_falls_with_epsilon() -> None:
    y, yhat = _continuous()
    mae = G("mae")(y, yhat)
    tight = G("epsilon_insensitive_0_01")(y, yhat)
    loose = G("epsilon_insensitive_0_5")(y, yhat)
    assert 0.0 <= loose <= tight <= mae + 1e-12


def test_an_adjusted_r2_never_exceeds_the_plain_r2() -> None:
    y, yhat = _continuous()
    assert G("adjusted_r2")(y, yhat) <= G("r2_score")(y, yhat) + 1e-12


def test_mape_vanishes_on_a_perfect_prediction_and_ignores_scaling() -> None:
    y, yhat = _continuous()
    assert float(G("mape")(y, y)) == pytest.approx(0.0, abs=1e-12)
    assert _close(G("mape")(y, yhat), G("mape")(5.0 * y, 5.0 * yhat))


def test_smape_stays_inside_zero_and_two() -> None:
    y, yhat = _continuous()
    assert 0.0 <= G("smape")(y, yhat) <= 2.0 + 1e-9


def test_the_largest_error_is_at_least_the_mean_error() -> None:
    y, yhat = _continuous()
    assert G("max_error")(y, yhat) >= G("mae")(y, yhat)


def test_the_quartiles_are_ordered() -> None:
    y, _ = _continuous()
    assert G("percentile_25")(y, y) <= G("median")(y, y) <= G("percentile_75")(y, y)


def test_a_trimmed_mean_sits_between_the_median_and_the_mean() -> None:
    y, _ = _continuous()
    trimmed = G("trimmed_mean_10")(y, y)
    assert G("median")(y, y) <= trimmed <= G("mean")(y, y) or G("mean")(y, y) <= trimmed <= G(
        "median"
    )(y, y)


def test_the_durbin_watson_statistic_stays_inside_zero_and_four() -> None:
    y, yhat = _continuous()
    assert 0.0 <= G("durbin_watson")(y, yhat) <= 4.0 + 1e-9


def test_hedges_g_is_a_small_sample_correction_of_cohens_d() -> None:
    y, yhat = _continuous()
    assert abs(G("hedges_g")(y, yhat) - G("cohens_d")(y, yhat)) < 0.2


def test_cohens_d_changes_sign_when_the_arguments_swap() -> None:
    y, yhat = _continuous()
    assert _close(G("cohens_d")(y, yhat), -G("cohens_d")(yhat, y))


# ---------------------------------------------------------------------------
# Classification: the micro averages must coincide with plain accuracy on a
# single-label problem, because every sample then contributes exactly one
# true positive.  The 0.75/0.75/0.75 triple that the audit found came from a
# metric that counted positives per class instead.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["precision_micro", "recall_micro", "f1_micro", "hamming_score"])
def test_a_micro_average_equals_accuracy_on_single_labels(name: str) -> None:
    y, yhat = _labels()
    assert _close(G(name)(y, yhat), G("accuracy")(y, yhat))


def test_error_rate_is_one_minus_accuracy() -> None:
    y, yhat = _labels()
    assert _close(G("error_rate")(y, yhat), 1.0 - G("accuracy")(y, yhat))


def test_the_zero_one_loss_is_the_error_rate() -> None:
    y, yhat = _labels()
    assert _close(G("zero_one_loss")(y, yhat), G("error_rate")(y, yhat))


def test_specificity_macro_equals_balanced_accuracy_on_two_classes() -> None:
    y, yhat = _labels()
    assert _close(G("specificity_macro")(y, yhat), G("balanced_accuracy")(y, yhat))


def test_the_negative_predictive_value_is_one_minus_the_false_omission_rate() -> None:
    y, yhat = _labels()
    assert _close(G("negative_predictive_value")(y, yhat), 1.0 - G("false_omission_rate")(y, yhat))


def test_f1_is_the_harmonic_mean_of_precision_and_recall() -> None:
    y, yhat = _labels()
    p = G("precision")(y, yhat)
    r = G("recall")(y, yhat)
    assert _close(G("f1_score")(y, yhat), 2.0 * p * r / (p + r))


def test_youden_j_is_recall_plus_specificity_minus_one() -> None:
    y, yhat = _labels()
    assert _close(G("youden_j")(y, yhat), G("recall")(y, yhat) + G("specificity")(y, yhat) - 1.0)


def test_the_roc_auc_is_the_midpoint_of_youden_j() -> None:
    y, yhat = _labels()
    assert _close(G("roc_auc")(y, yhat), (G("youden_j")(y, yhat) + 1.0) / 2.0)


def test_a_higher_beta_moves_fbeta_toward_recall() -> None:
    y, yhat = _labels()
    assert G("fbeta_0_5")(y, yhat) <= G("f1_score")(y, yhat) <= G("fbeta_2")(y, yhat) + 1e-12


def test_f1_macro_is_the_mean_of_the_class_f1_scores() -> None:
    y, yhat = _labels()
    assert _close(G("f1_macro")(y, yhat), (G("f1_class_0")(y, yhat) + G("f1_score")(y, yhat)) / 2.0)


def test_the_multiclass_brier_score_is_the_sum_over_both_class_brier_scores() -> None:
    y, yhat = _labels()
    assert _close(G("brier_score")(y, yhat), 2.0 * G("brier_binary")(y, yhat))


def test_the_macro_brier_score_equals_the_binary_one_on_two_classes() -> None:
    y, yhat = _labels()
    assert _close(G("brier_macro")(y, yhat), G("brier_binary")(y, yhat))


def test_a_perfect_multilabel_prediction_is_the_best_score() -> None:
    truth, _ = fixture("multilabel")
    assert float(G("multilabel_hamming_loss")(truth, truth)) == pytest.approx(0.0, abs=1e-12)
    assert float(G("subset_accuracy")(truth, truth)) == pytest.approx(1.0, abs=1e-12)
    assert float(G("multilabel_jaccard_micro")(truth, truth)) == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Clustering: every coefficient here is a function of the contingency table, so
# renaming a cluster must not move the number.
# ---------------------------------------------------------------------------
def _relabelled(k: int = 3) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    truth, prediction = fixture("clusters")
    forward = np.arange(k)[::-1]
    return (truth, prediction), (forward[truth], forward[prediction])


@pytest.mark.parametrize(
    "name",
    ["rand_index", "adjusted_rand_index", "cluster_nmi", "info_variation", "fowlkes_mallows_score"],
)
def test_a_cluster_coefficient_ignores_the_names_of_the_clusters(name: str) -> None:
    plain, renamed = _relabelled()
    assert _close(G(name)(*plain), G(name)(*renamed))


@pytest.mark.parametrize(
    "name", ["rand_index", "adjusted_rand_index", "cluster_nmi", "purity_score"]
)
def test_a_perfect_partition_scores_one(name: str) -> None:
    truth, _ = fixture("clusters")
    assert float(G(name)(truth, truth)) == pytest.approx(1.0, abs=1e-9)


def test_the_mean_cluster_size_times_the_cluster_count_is_the_point_count() -> None:
    truth, prediction = fixture("clusters")
    clusters = G("n_clusters")(truth, prediction)
    assert _close(G("cluster_size_mean")(truth, prediction) * clusters, float(truth.size))


def test_the_largest_and_smallest_shares_cannot_exceed_one() -> None:
    truth, prediction = fixture("clusters")
    assert (
        G("largest_cluster_fraction")(truth, prediction)
        + G("smallest_cluster_fraction")(truth, prediction)
        <= 1.0 + 1e-9
    )


def test_the_internal_indices_stay_inside_their_ranges() -> None:
    features, labels = fixture("features_labels")
    assert 0.0 <= G("davies_bouldin_score")(features, labels)
    assert 0.0 <= G("calinski_harabasz_score")(features, labels)
    assert -1.0 <= G("silhouette_score")(features, labels) <= 1.0


# ---------------------------------------------------------------------------
# Ranking: gain is non-negative, so a longer list cannot score lower.
# ---------------------------------------------------------------------------
def test_a_discounted_gain_grows_with_the_cutoff() -> None:
    truth, scores = fixture("scores")
    assert G("dcg_at_5")(truth, scores) <= G("dcg_at_10")(truth, scores) + 1e-9


def test_a_normalised_discounted_gain_stays_inside_zero_and_one() -> None:
    truth, scores = fixture("scores")
    assert G("ndcg_at_10")(truth, scores) <= 1.0 + 1e-9


def test_a_longer_cutoff_lowers_precision_and_raises_recall() -> None:
    truth, scores = fixture("scores")
    assert G("precision_at_10")(truth, scores) <= G("precision_at_5")(truth, scores) + 1e-9
    assert G("recall_at_10")(truth, scores) >= G("recall_at_5")(truth, scores) - 1e-12


def test_a_deeper_cutoff_finds_at_least_as_many_positive_lists() -> None:
    truth, scores = fixture("scores")
    assert G("hit_rate_at_10")(truth, scores) >= G("hit_rate_at_5")(truth, scores)


@pytest.mark.parametrize(
    "name", ["err_at_10", "rbp_at_10", "mrr_at_10", "r_precision", "average_precision"]
)
def test_a_ranking_coefficient_stays_inside_zero_and_one(name: str) -> None:
    truth, scores = fixture("scores")
    assert 0.0 - 1e-12 <= G(name)(truth, scores) <= 1.0 + 1e-9


# ---------------------------------------------------------------------------
# Information: the identities that tie the coefficients together.  A swapped
# conditional exposed the uncertainty coefficient bug, so these carry the most
# weight per line.
# ---------------------------------------------------------------------------
def test_mutual_information_is_marginal_entropy_minus_conditional_entropy() -> None:
    a, b = fixture("discrete")
    assert _close(
        G("mutual_information")(a, b),
        G("shannon_entropy")(a, a) - G("conditional_entropy_x_given_y")(a, b),
    )


def test_the_joint_entropy_is_the_marginal_plus_the_conditional() -> None:
    a, b = fixture("discrete")
    assert _close(
        G("joint_entropy_bits")(a, b),
        G("shannon_entropy")(a, a) + G("conditional_entropy_y_given_x")(a, b),
    )


def test_a_conditional_entropy_never_exceeds_the_marginal() -> None:
    a, b = fixture("discrete")
    assert G("conditional_entropy_x_given_y")(a, b) <= G("shannon_entropy")(a, a) + 1e-9


def test_a_kl_divergence_is_non_negative_and_not_symmetric() -> None:
    a, b = fixture("discrete")
    assert G("kl_divergence")(a, b) >= -1e-12
    assert not _close(G("kl_divergence")(a, b), G("kl_divergence")(b, a))


def test_the_jensen_shannon_divergence_is_symmetric() -> None:
    a, b = fixture("discrete")
    assert _close(G("jensen_shannon_divergence")(a, b), G("jensen_shannon_divergence")(b, a))


def test_the_nats_variants_are_the_bit_variants_times_log_two() -> None:
    a, b = fixture("discrete")
    assert _close(G("shannon_entropy_nats")(a, a), G("shannon_entropy")(a, a) * np.log(2.0))
    assert _close(G("mutual_information_nats")(a, b), G("mutual_information")(a, b) * np.log(2.0))


def test_the_normalised_entropy_is_the_entropy_over_the_uniform_maximum() -> None:
    a, _ = fixture("discrete")
    assert _close(G("normalized_entropy")(a, a), G("shannon_entropy")(a, a) / np.log2(5.0))


def test_the_perplexity_is_two_to_the_entropy() -> None:
    a, _ = fixture("discrete")
    assert _close(G("perplexity")(a, a), 2.0 ** G("shannon_entropy")(a, a))


# ---------------------------------------------------------------------------
# Agreement on ratings: all four raters give the same value per unit.
# ---------------------------------------------------------------------------
def _perfect_ratings() -> np.ndarray:
    values = np.array([0, 1, 2, 3, 4] * 8)
    return np.tile(values[:, None], (1, 4))


def test_pabak_is_two_observed_agreement_minus_one() -> None:
    ratings = _perfect_ratings()
    assert _close(
        G("pabak")(ratings, ratings), 2.0 * G("observed_agreement")(ratings, ratings) - 1.0
    )


def test_observed_agreement_is_percent_agreement() -> None:
    ratings = _perfect_ratings()
    assert _close(
        G("observed_agreement")(ratings, ratings), G("percent_agreement")(ratings, ratings)
    )


@pytest.mark.parametrize("name", ["icc_1_1", "icc_2_1", "icc_3_1", "krippendorff_alpha_interval"])
def test_a_reliability_coefficient_cannot_exceed_one(name: str) -> None:
    truth, prediction = fixture("ratings")
    assert G(name)(truth, prediction) <= 1.0 + 1e-9


def test_kr21_never_exceeds_kr20() -> None:
    truth, _ = fixture("binary_ratings")
    assert G("kr21")(truth, truth) <= G("kr20")(truth, truth) + 1e-9


# ---------------------------------------------------------------------------
# Time series: a forecast error is a paired difference, so it behaves like one.
# ---------------------------------------------------------------------------
def test_the_series_rmse_is_the_square_root_of_the_series_mse() -> None:
    truth, prediction = fixture("series")
    assert _close(G("ts_rmse")(truth, prediction), np.sqrt(G("ts_mse")(truth, prediction)))


def test_a_series_error_is_zero_on_a_perfect_forecast() -> None:
    truth, _ = fixture("series")
    assert float(G("ts_mae")(truth, truth)) == pytest.approx(0.0, abs=1e-12)
    assert float(G("ts_mape")(truth, truth)) == pytest.approx(0.0, abs=1e-12)


def test_a_level_shift_leaves_a_series_error_unchanged() -> None:
    truth, prediction = fixture("series")
    assert _close(G("ts_mae")(truth + 7.0, prediction + 7.0), G("ts_mae")(truth, prediction))
    assert _close(G("ts_bias")(truth + 7.0, prediction + 7.0), G("ts_bias")(truth, prediction))


def test_a_series_error_is_one_homogeneous() -> None:
    truth, prediction = fixture("series")
    assert _close(G("ts_mae")(2.0 * truth, 2.0 * prediction), 2.0 * G("ts_mae")(truth, prediction))


def test_a_series_mape_ignores_scaling() -> None:
    truth, prediction = fixture("series")
    assert _close(G("ts_mape")(3.0 * truth, 3.0 * prediction), G("ts_mape")(truth, prediction))


def test_a_perfect_series_forecast_scores_one_on_r2() -> None:
    truth, _ = fixture("series")
    assert float(G("ts_r2_forecast")(truth, truth)) == pytest.approx(1.0, abs=1e-9)


def test_the_largest_series_error_is_at_least_the_mean_error() -> None:
    truth, prediction = fixture("series")
    assert G("ts_max_error")(truth, prediction) >= G("ts_mae")(truth, prediction)
