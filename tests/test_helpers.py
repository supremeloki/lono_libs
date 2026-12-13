"""Edge cases of the shared numeric helpers in ``lono_libs._utils``.

The metric contract tests call each helper through a public metric, which means
the error branches - unequal shapes, empty input, an unknown statistic, a
degenerate correlation - were never executed.  They are part of the public
promise too: a caller who passes ragged data must get a clear error, not a
plausible number.
"""

from __future__ import annotations

import numpy as np
import pytest

from lono_libs._utils import (
    ClassCounts,
    aggregate_stat,
    as_array,
    as_float,
    average_precision_at,
    binary_counts,
    binary_entropy,
    check_metric_inputs,
    check_pair,
    check_pair_float,
    class_counts,
    dcg_at,
    discrete_counts,
    entropy,
    err_at,
    hamming,
    hits_at,
    joint_entropy,
    kendall_tau_b,
    kl_divergence,
    mean_or,
    multilabel_samples,
    mutual_information,
    nan_to_num,
    ndcg_at,
    pearson,
    positive_index,
    pr_curve,
    precision_at,
    rankdata,
    ranking_relevance,
    rbp_at,
    recall_at,
    reciprocal_rank_at,
    resolve_pos_label,
    roc_auc_binary,
    safe_div,
    stat_values,
    trapezoid,
)


def test_as_array_rejects_an_empty_input():
    with pytest.raises(ValueError, match="must not be empty"):
        as_array([])


def test_check_pair_reports_both_shapes():
    with pytest.raises(ValueError, match=r"\(2,\) and \(3,\)"):
        check_pair([1, 2], [1, 2, 3])


def test_as_float_rejects_text():
    with pytest.raises(ValueError, match="must be numeric"):
        as_float(["a", "b"])


def test_check_pair_float_rejects_text():
    with pytest.raises(ValueError, match="must be numeric"):
        check_pair_float(["a", "b"], ["c", "d"])


def test_string_metrics_skip_the_numeric_contract():
    check_metric_inputs("levenshtein", "strings", "abc", "abd")


def test_ragged_input_is_left_to_the_metric():
    ragged = [[1, 2], [3]]
    check_metric_inputs("jaccard", "discrete", ragged, ragged)


def test_scalar_inputs_are_left_alone():
    check_metric_inputs("pearson", "continuous", 1.0, 2.0)


def test_an_empty_array_is_rejected_by_name():
    with pytest.raises(ValueError, match="needs at least one observation"):
        check_metric_inputs("mae", "continuous", [], [])


def test_paired_kinds_need_the_same_shape():
    with pytest.raises(ValueError, match="same shape"):
        check_metric_inputs("mae", "continuous", [1, 2], [1, 2, 3])


def test_row_aligned_kinds_need_only_the_same_row_count():
    with pytest.raises(ValueError, match="same number of them"):
        check_metric_inputs("roc_auc", "proba", [0, 1], [[0.2, 0.8]])


def test_nan_is_rejected_with_a_count():
    with pytest.raises(ValueError, match="1 non-finite"):
        check_metric_inputs("mae", "continuous", [1.0, np.nan], [1.0, 2.0])


def test_safe_div_handles_a_scalar_and_an_array():
    assert safe_div(1.0, 0.0) == 0.0
    assert safe_div(3.0, 2.0) == 1.5
    assert np.allclose(safe_div([1.0, 2.0], [2.0, 0.0]), [0.5, 0.0])


def test_mean_or_and_nan_to_num_have_defaults():
    assert mean_or([]) == 0.0
    assert mean_or([1.0, np.nan], default=7.0) == 7.0
    assert nan_to_num(float("nan"), default=-1.0) == -1.0
    assert nan_to_num(2.5) == 2.5


def test_class_counts_accepts_a_flat_sample_weight():
    counts = class_counts([1, 0, 1], [1, 1, 0], sample_weight=[[1.0], [2.0], [1.0]])
    assert counts.total == 4
    assert counts.micro["tp"] == 1.0


def test_class_counts_rejects_a_short_weight_vector():
    with pytest.raises(ValueError, match="one entry per sample"):
        class_counts([1, 0], [1, 0], sample_weight=[1.0])


def test_class_counts_rejects_negative_weights():
    with pytest.raises(ValueError, match="non-negative"):
        class_counts([1, 0], [1, 0], sample_weight=[1.0, -1.0])


def test_class_counts_counts_a_multilabel_matrix_per_column():
    counts = class_counts([[1, 0], [0, 1]], [[1, 0], [1, 1]])
    assert list(counts.labels) == [0, 1]
    assert list(counts.tp) == [1.0, 1.0]


def test_class_counts_honours_an_explicit_label_list():
    counts = class_counts([0, 1], [0, 1], labels=[0, 1, 2])
    assert list(counts.support) == [1.0, 1.0, 0.0]


def test_an_empty_label_list_is_rejected():
    with pytest.raises(ValueError, match="no labels present"):
        class_counts([0, 1], [0, 1], labels=[])


def test_binary_counts_rejects_three_classes():
    with pytest.raises(ValueError, match="3 classes"):
        binary_counts([0, 1, 2], [0, 1, 2])


def test_binary_counts_accepts_an_explicit_positive_label():
    assert binary_counts([0, 2, 2], [0, 2, 0], pos_label=2) == (1.0, 0.0, 1.0, 1.0)


def test_binary_counts_needs_one_dimension():
    with pytest.raises(ValueError, match="one-dimensional"):
        binary_counts([[0], [1]], [[0], [1]])


def test_resolve_pos_label_prefers_one_and_falls_back_to_last():
    assert resolve_pos_label([0, 1, 2]) == 1
    assert resolve_pos_label([0, 2]) == 2
    assert resolve_pos_label([0, 1], pos_label=0) == 0


def test_positive_index_of_an_empty_count_table_is_zero():
    empty = ClassCounts(
        np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([])
    )
    assert positive_index(empty) == 0


def test_positive_index_falls_back_when_the_label_is_absent():
    counts = class_counts([0, 1], [0, 1])
    assert positive_index(counts, pos_label=9) == 1


def _counts() -> ClassCounts:
    return class_counts(
        np.array([1, 1, 0, 0, 1, 0]),
        np.array([1, 0, 0, 1, 1, 0]),
        labels=[0, 1],
    )


@pytest.mark.parametrize(
    "stat",
    ["precision", "recall", "specificity", "npv", "fpr", "fnr", "jaccard", "dice", "fbeta"],
)
def test_every_supported_statistic_is_computed(stat: str) -> None:
    assert np.all(np.isfinite(stat_values(_counts(), stat)))


def test_an_unknown_statistic_is_rejected():
    with pytest.raises(ValueError, match="unknown statistic"):
        stat_values(_counts(), "nope")


def test_unknown_statistics_are_rejected_inside_every_average():
    with pytest.raises(ValueError, match="unknown statistic"):
        aggregate_stat(_counts(), "nope", "macro")
    with pytest.raises(ValueError, match="unknown statistic"):
        aggregate_stat(_counts(), "nope", "micro")


def test_every_average_of_every_statistic_is_finite():
    for stat in ("precision", "recall", "f1", "specificity", "jaccard"):
        for average in ("binary", "micro", "macro", "weighted", "samples"):
            assert np.isfinite(aggregate_stat(_counts(), stat, average))


def test_an_unknown_average_is_rejected():
    with pytest.raises(ValueError, match="unknown average"):
        aggregate_stat(_counts(), "precision", "nope")


def test_a_weighted_average_without_support_falls_back_to_the_mean():
    counts = ClassCounts(
        np.array([0]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([0.0]),
    )
    assert aggregate_stat(counts, "precision", "weighted") == 0.0


def test_multilabel_samples_needs_a_matrix():
    with pytest.raises(ValueError, match="2-D indicator matrix"):
        multilabel_samples([1, 0], [1, 0], "precision")


def test_multilabel_samples_computes_every_statistic():
    true = np.array([[1, 0], [1, 0]])
    pred = np.array([[1, 1], [0, 0]])
    for stat in ("precision", "recall", "f1", "jaccard", "dice"):
        assert np.isfinite(multilabel_samples(true, pred, stat))
    with pytest.raises(ValueError, match="unknown statistic"):
        multilabel_samples(true, pred, "nope")


def test_hamming_counts_disagreements():
    assert hamming([1, 0, 1], [1, 1, 0]) == pytest.approx(2 / 3)


def test_rankdata_breaks_ties_with_average_ranks():
    assert list(rankdata([3.0, 1.0, 1.0])) == [3.0, 1.5, 1.5]


def test_ranking_relevance_maps_named_labels_to_the_positive_one():
    relevance = ranking_relevance(["no", "yes", "no"], [0.1, 0.9, 0.5])
    assert list(relevance) == [1.0, 0.0, 0.0]


@pytest.mark.parametrize("rel", [np.array([0.0, 0.0]), np.array([1.0, 0.0])])
def test_precision_at_guards_against_a_zero_k(rel: np.ndarray) -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        precision_at(rel, 0)


def test_precision_at_on_no_relevant_documents_is_zero():
    assert precision_at(np.array([0.0, 0.0]), 2) == 0.0


def test_recall_and_average_precision_guard_an_empty_relevance():
    empty = np.array([], dtype=float)
    assert recall_at(empty, 3) == 0.0
    assert average_precision_at(empty) == 0.0


def test_average_precision_accepts_a_cutoff():
    rel = np.array([1.0, 0.0, 1.0])
    assert average_precision_at(rel, k=2) == pytest.approx(0.5)


def test_dcg_accepts_linear_gain_and_rejects_an_unknown_one():
    rel = np.array([2.0, 1.0])
    assert dcg_at(rel, 2, gain="linear") > 0
    assert dcg_at(rel, 0) == 0.0
    with pytest.raises(ValueError, match="unknown gain"):
        dcg_at(rel, 2, gain="cubic")


def test_ndcg_of_an_all_zero_relevance_is_zero():
    assert ndcg_at(np.array([0.0, 0.0]), 2) == 0.0


def test_err_without_a_relevance_scale_falls_back_to_binary():
    assert err_at(np.array([1.0, 0.0]), 2, max_relevance=0.0) > 0


def test_rbp_and_hits_are_bounded():
    rel = np.array([1.0, 0.0])
    assert 0.0 < rbp_at(rel, 2) <= 1.0
    assert hits_at(rel, 1) == 1.0
    assert reciprocal_rank_at(rel, 0) == 0.0


def test_roc_auc_of_a_single_class_is_a_half():
    assert roc_auc_binary([1, 1, 1], [0.1, 0.2, 0.3]) == 0.5


def test_pr_curve_starts_at_one_and_zero():
    precision, recall = pr_curve([1, 0, 1], [0.9, 0.5, 0.2])
    assert precision[0] == 1.0 and recall[0] == 0.0
    assert len(precision) == len(recall) == 4


def test_binary_entropy_is_zero_at_the_bounds():
    assert binary_entropy(0.0) == pytest.approx(0.0, abs=1e-9)
    assert binary_entropy(0.5) == pytest.approx(1.0)


def test_trapezoid_matches_the_rectangle():
    assert trapezoid(np.array([1.0, 1.0]), np.array([0.0, 2.0])) == pytest.approx(2.0)


def test_discrete_counts_and_entropy():
    assert list(discrete_counts([1, 1, 2])) == [2.0, 1.0]
    assert entropy([]) == 0.0
    assert entropy([1, 1, 1]) == 0.0


def test_joint_entropy_needs_equal_lengths():
    with pytest.raises(ValueError, match="same length"):
        joint_entropy([1, 0], [1])


def test_mutual_information_is_symmetric():
    x, y = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
    assert mutual_information(x, y) == pytest.approx(mutual_information(y, x))


def test_kl_divergence_error_branches():
    with pytest.raises(ValueError, match="same shape"):
        kl_divergence([1.0, 0.0], [1.0])
    with pytest.raises(ValueError, match="non-negative"):
        kl_divergence([-1.0, 2.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="positive mass"):
        kl_divergence([0.0, 0.0], [1.0, 1.0])
    assert kl_divergence([1.0, 0.0], [0.0, 1.0]) == float("inf")


def test_pearson_guards_length_and_spread():
    with pytest.raises(ValueError, match="same length"):
        pearson([1.0, 2.0], [1.0])
    assert pearson([1.0], [2.0]) == 0.0
    assert pearson([1.0, 1.0], [2.0, 3.0]) == 0.0


def test_kendall_tau_b_guards_degenerate_input():
    assert kendall_tau_b([1.0], [2.0]) == 0.0
    assert kendall_tau_b([1.0, 1.0], [1.0, 1.0]) == 0.0
