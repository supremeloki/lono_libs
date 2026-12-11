"""Every metric rejects inputs that cannot describe the same observations.

The contract suite proved each metric runs on a good fixture. It never asked
what happens when the caller's two arrays disagree, are empty, or contain NaN -
and 276 metrics answered with a plausible number instead of an error. These
tests hold the new single-point rule in :func:`lono_libs._utils.check_metric_inputs`
for all thousand metrics, not a sample.
"""

from __future__ import annotations

import numpy as np
import pytest

import lono_libs as lono

from ._fixtures import fixture

SPECS = lono.all_specs()
STRING_SPECS = [spec for spec in SPECS if spec.kind == "strings"]
NUMERIC_SPECS = [spec for spec in SPECS if spec.kind != "strings"]


def _aligned_inputs(spec):
    y_true, y_pred = fixture(spec.kind)
    a = np.asarray(y_true)
    b = np.asarray(y_pred)
    if a.ndim == 0 or b.ndim == 0:
        return None
    return a, b


def test_a_shorter_second_input_is_rejected_everywhere() -> None:
    failures = []
    for spec in NUMERIC_SPECS:
        pair = _aligned_inputs(spec)
        if pair is None:
            continue
        a, b = pair
        if b.shape[0] < 2:
            continue
        try:
            spec.fn(a, b[:-1])
        except ValueError:
            continue
        failures.append(spec.name)
    assert failures == []


def test_empty_inputs_are_rejected_everywhere() -> None:
    failures = []
    for spec in NUMERIC_SPECS:
        pair = _aligned_inputs(spec)
        if pair is None:
            continue
        a, b = pair
        try:
            spec.fn(a[:0], b[:0])
        except ValueError:
            continue
        failures.append(spec.name)
    assert failures == []


def test_nan_is_rejected_everywhere() -> None:
    failures = []
    for spec in NUMERIC_SPECS:
        pair = _aligned_inputs(spec)
        if pair is None or pair[0].dtype.kind != "f":
            continue
        a, b = pair
        poisoned = a.copy()
        poisoned.flat[0] = np.nan
        try:
            spec.fn(poisoned, b)
        except ValueError:
            continue
        failures.append(spec.name)
    assert failures == []


def test_the_error_names_the_metric_and_both_shapes() -> None:
    with pytest.raises(ValueError) as excinfo:
        lono.get_metric("accuracy")([1, 0, 1, 1], [1, 0, 1])
    message = str(excinfo.value)
    assert "accuracy" in message
    assert "(4,)" in message and "(3,)" in message


def test_the_nan_error_says_what_to_do() -> None:
    with pytest.raises(ValueError) as excinfo:
        lono.mae([1.0, np.nan, 3.0], [1.0, 2.0, 3.0])
    message = str(excinfo.value)
    assert "NaN" in message and "numpy.isfinite" in message


def test_string_metrics_still_accept_two_strings() -> None:
    assert STRING_SPECS, "the catalog is expected to contain string metrics"
    for spec in STRING_SPECS:
        value = spec.fn("kitten", "sitting")
        assert np.isfinite(float(value))


def test_a_silhouette_score_cannot_be_computed_from_misaligned_labels() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    labels = rng.integers(0, 3, 60)
    with pytest.raises(ValueError):
        lono.silhouette_score(X, labels[:-1])
