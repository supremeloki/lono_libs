"""The ratings family is a matrix family, so testing it with vectors is half a test.

Ninety-eight registered metrics declare ``kind="ratings"``. The reference
fixtures feed every one of them a two-column table, which means the three-rater
and four-rater code paths — the ones Fleiss, Randolph, Conger, Gwet and the
pairwise kappa family exist for — were never executed. This module drives the
public functions with real multi-rater matrices and pins the two properties a
user depends on: the number is finite (never ``nan``) and the multi-rater answer
is the mean of the pairwise answers.
"""

from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pytest

import lono_libs as lono
from lono_libs.metrics.agreement import _matrix

RATINGS = sorted(spec.name for spec in lono.all_specs() if spec.kind == "ratings")

# Three raters, eight items, with one item where they disagree completely.
THREE = np.array(
    [
        [0, 1, 2, 1, 0, 2, 1, 1],
        [0, 1, 1, 1, 0, 2, 1, 2],
        [0, 0, 2, 1, 1, 2, 1, 1],
    ],
    dtype=int,
).T

# Every rater gives the same answer: the only matrix where a kappa is 1.0.
UNANIMOUS = np.column_stack([[0, 1, 2, 1, 0, 2, 1, 1]] * 3)

# Four raters, same items, one rater shifted: exercises the m > 2 branches of
# every "all pairs" formula instead of silently reading the first two columns.
FOUR = np.column_stack([THREE, np.array([1, 1, 2, 1, 0, 2, 0, 1])])


def test_the_family_is_wide_enough_to_be_worth_testing() -> None:
    assert len(RATINGS) >= 90


@pytest.mark.parametrize("name", RATINGS)
@pytest.mark.parametrize("matrix", [THREE, FOUR], ids=["three_raters", "four_raters"])
def test_every_ratings_metric_returns_a_finite_number(name: str, matrix: np.ndarray) -> None:
    value = float(lono.get_metric(name)(matrix, matrix))
    assert math.isfinite(value), f"{name} returned {value} on a {matrix.shape[1]}-rater matrix"


@pytest.mark.parametrize("name", RATINGS)
def test_a_constant_matrix_does_not_leak_a_numpy_warning(name: str) -> None:
    """A degenerate matrix is answered with a number, not a RuntimeWarning."""

    constant = np.zeros((8, 3), dtype=int)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = float(lono.get_metric(name)(constant, constant))
    assert math.isfinite(value)
    assert [str(w.message) for w in caught] == [], f"{name} warned: {caught}"


def test_mcdonald_omega_refuses_a_constant_item_without_a_warning() -> None:
    """Regression: ``np.corrcoef`` divided by a zero std and the NaN was patched over.

    The old code replaced a zero standard deviation with 1.0, which still let
    ``np.corrcoef`` emit "invalid value encountered in divide" and then discarded
    the NaN with ``nan_to_num``. The caller saw 0.0 plus a warning pointing inside
    NumPy; the value is still 0.0, the warning is gone.
    """

    matrix = np.column_stack(
        [np.zeros(8), np.array([0, 1, 2, 1, 0, 2, 1, 1]), np.array([2, 1, 0, 1, 2, 0, 1, 2])]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = lono.mcdonald_omega(matrix, matrix)
    assert value == 0.0
    assert caught == []


def test_the_mean_pairwise_kappa_is_the_mean_of_the_pairwise_kappas() -> None:
    pairs = [
        lono.cohen_kappa_raters(THREE[:, [i, j]], THREE[:, [i, j]])
        for i, j in itertools.combinations(range(THREE.shape[1]), 2)
    ]
    assert lono.mean_pairwise_kappa(THREE, THREE) == pytest.approx(float(np.mean(pairs)))
    assert lono.max_pairwise_kappa(THREE, THREE) == pytest.approx(max(pairs))
    assert lono.min_pairwise_kappa(THREE, THREE) == pytest.approx(min(pairs))
    # The spread is the *sample* standard deviation of the pair values (ddof=1),
    # the same choice `statistics.stdev` makes; a population stdev here would
    # shrink as raters are added even when they do not disagree more.
    assert lono.std_pairwise_kappa(THREE, THREE) == pytest.approx(float(np.std(pairs, ddof=1)))


def test_two_rater_matrix_is_the_vector_answer() -> None:
    """A two-column table must reduce to the same number as two flat rating vectors."""

    two = THREE[:, :2]
    assert lono.cohen_kappa_raters(two, two) == pytest.approx(
        lono.cohen_kappa_raters(THREE[:, 0], THREE[:, 1])
    )


def test_flatter_ci_does_not_depend_on_the_extra_raters() -> None:
    """Fleiss reads every column of the table, not only the first two.

    Four raters who are less aligned than the first two must produce a lower
    Fleiss kappa; a formula that quietly read only columns 0 and 1 would return
    the two-rater number for both tables.
    """

    two = float(lono.fleiss_kappa(FOUR[:, :2], FOUR[:, :2]))
    many = float(lono.fleiss_kappa(FOUR, FOUR))
    assert two == pytest.approx(0.6)
    assert many == pytest.approx(0.4)
    assert many < two


def test_perfect_agreement_is_one_for_the_kappa_family() -> None:
    for name in ("cohen_kappa_raters", "fleiss_kappa", "conger_kappa", "randolph_kappa"):
        value = float(lono.get_metric(name)(UNANIMOUS, UNANIMOUS))
        assert value == pytest.approx(1.0), f"{name} on perfect agreement is {value}"


def test_weighted_kappa_orders_the_weights_by_severity() -> None:
    """Linear, power and ratio weights are three different disagreements, not one.

    The two columns of the table are the two raters; the three weighted schemes
    score the same disagreements differently. A single value repeated across all
    three names would mean the weight kind was ignored.
    """

    table = np.array(
        [
            [0, 2],
            [1, 1],
            [2, 0],
            [2, 1],
            [0, 0],
            [1, 2],
            [1, 0],
            [2, 2],
        ],
        dtype=int,
    )
    values = {
        name: float(lono.get_metric(name)(table, table))
        for name in (
            "weighted_kappa_linear",
            "weighted_kappa_quadratic",
            "kappa_weight_p3",
            "weighted_kappa_ratio",
        )
    }
    assert len({round(v, 6) for v in values.values()}) == len(values), values
    for name, value in values.items():
        assert -1.0 <= value <= 1.0, f"{name} returned {value}"
    # A cubic penalty penalises the 0-vs-2 jumps harder than a linear one, so on
    # this table (where those jumps are the disagreements) kappa is lower.
    assert values["kappa_weight_p3"] < values["weighted_kappa_linear"]


def test_mismatched_vector_lengths_are_rejected_by_name() -> None:
    with pytest.raises(ValueError, match="cohen_kappa_raters"):
        lono.cohen_kappa_raters([0, 1, 2], [0, 1])


@pytest.mark.parametrize("name", RATINGS)
def test_a_one_rater_table_is_rejected_with_a_message_that_names_it(name: str) -> None:
    """Regression: a single-rater table used to raise ``IndexError``.

    Twenty-one of the ninety-eight agreement metrics index ``mat[:, 1]``
    directly, so a one-column table reached NumPy and failed with "index 1 is
    out of bounds" — a traceback pointing at the library instead of at the
    argument. The validator now rejects the shape before the metric runs.
    """

    single = np.array([[0], [1], [2], [1]], dtype=int)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match=name):
            lono.get_metric(name)(single, single)
    assert caught == []


def test_the_matrix_helper_documents_its_two_shapes() -> None:
    assert _matrix([[0, 1], [1, 0]], [9, 9]).shape == (2, 2)
    assert _matrix([0, 1], [[0, 1], [1, 0]]).shape == (2, 2)
    assert _matrix([0, 1], [1, 0]).tolist() == [[0.0, 1.0], [1.0, 0.0]]
    with pytest.raises(ValueError, match="same length"):
        _matrix([0, 1, 2], [0, 1])
