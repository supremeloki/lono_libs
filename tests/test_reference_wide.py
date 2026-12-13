"""Re-run every multilabel reference on a second, harder fixture.

The main suite compares each metric with its reference on one fixture per input
kind.  That is enough to pin the formula, but not enough to pin the behaviour:
with five labels the macro and samples averages rest on a narrower label set,
and the multilabel ranking measures see a shorter list.  This module takes the
same references and runs them on a twelve-label fixture over the same truth.

The classification coefficients take hard indicators and the three ranking
coefficients take scores, so the fixture has two variants.
"""

from __future__ import annotations

import numpy as np
import pytest

from lono_libs import get_metric, get_spec
from tests._fixtures import fixture
from tests._references import REFERENCE_CHECKS

WIDE = "multilabel_wide"
RANKED = "multilabel_wide_ranked"


def _pairs():
    indicator_true, indicator_pred = fixture(WIDE)
    ranked_true, ranked_scores = fixture(RANKED)
    assert np.array_equal(indicator_true, ranked_true)
    for name, kind, reference in REFERENCE_CHECKS:
        spec = get_spec(name)
        if kind != "multilabel" or spec.kind != "multilabel":
            continue
        if spec.category == "ranking":
            yield name, reference, ranked_true, ranked_scores
        else:
            yield name, reference, indicator_true, indicator_pred


CASES = list(_pairs())


def test_the_wide_fixture_is_not_degenerate() -> None:
    y_true, y_score = fixture(RANKED)
    relevant = y_true.sum(axis=1)
    assert y_true.shape == (60, 12)
    assert 1 <= int(relevant.min()) and int(relevant.max()) <= 12
    # A cutoff of ten, three and one must all fall below the label count, or the
    # ranking metrics would again measure the whole list.
    assert 10 < y_true.shape[1]
    assert np.unique(y_score).size < y_score.size


def test_references_cover_the_multilabel_metrics() -> None:
    assert len(CASES) >= 16


@pytest.mark.parametrize("name,reference,y_true,y_pred", CASES, ids=[case[0] for case in CASES])
def test_metric_matches_reference_on_the_wide_fixture(
    name: str, reference, y_true: np.ndarray, y_pred: np.ndarray
) -> None:
    got = float(get_metric(name)(y_true, y_pred))
    expected = float(reference(y_true, y_pred))
    assert abs(got - expected) <= max(1e-9, 1e-7 * abs(expected))
