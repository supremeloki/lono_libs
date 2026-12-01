"""Contract test: every registered metric runs and returns a finite scalar."""

from __future__ import annotations

import numpy as np
import pytest

import lono_libs as lono

from ._fixtures import fixture

SPECS = lono.all_specs()


def test_catalog_is_complete():
    assert len(SPECS) == 1000


@pytest.mark.parametrize("spec", SPECS, ids=[s.name for s in SPECS])
def test_metric_returns_finite_scalar(spec):
    y_true, y_pred = fixture(spec.kind)
    value = spec.fn(y_true, y_pred)
    assert np.isscalar(value) or np.ndim(value) == 0, f"{spec.name} returned {type(value)}"
    value = float(value)
    assert np.isfinite(value), f"{spec.name} returned {value!r}"


@pytest.mark.parametrize("spec", SPECS, ids=[s.name for s in SPECS])
def test_metric_metadata_matches_direction(spec):
    # The direction flag must be a plain bool and a metric must be safe to call
    # twice with the same input.
    assert isinstance(spec.higher_is_better, bool)
    y_true, y_pred = fixture(spec.kind)
    assert spec.fn(y_true, y_pred) == spec.fn(y_true, y_pred)
