"""Numerical agreement with independent reference implementations.

``tests/_references.py`` holds 752 formulas written directly against NumPy,
SciPy and scikit-learn.  This module runs every one of them on the fixture for
its declared input kind and compares the result with the library to 1e-7
relative tolerance.  Before this file existed only 31 of the 1000 metrics had a
number to check against; the assertion on ``MIN_REFERENCED`` keeps the coverage
from quietly shrinking.
"""

from __future__ import annotations

import numpy as np
import pytest

import lono_libs

from ._fixtures import fixture
from ._references import REFERENCE_CHECKS, reference_names

MIN_REFERENCED = 1000

_CACHE: dict[str, tuple] = {}


def _pair(kind: str):
    if kind not in _CACHE:
        _CACHE[kind] = fixture(kind)
    return _CACHE[kind]


def test_reference_coverage_is_wide_enough():
    names = reference_names()
    assert len(names) >= MIN_REFERENCED, f"only {len(names)} metrics have a reference"
    known = set(lono_libs.list_metrics())
    unknown = sorted(names - known)
    assert not unknown, f"references for metrics that do not exist: {unknown}"


@pytest.mark.parametrize(
    "name,kind,reference", REFERENCE_CHECKS, ids=[c[0] for c in REFERENCE_CHECKS]
)
def test_matches_reference(name, kind, reference):
    y_true, y_pred = _pair(kind)
    got = float(lono_libs.get_metric(name)(y_true, y_pred))
    expected = float(reference(y_true, y_pred))
    assert np.isfinite(got), f"{name} returned a non-finite value: {got}"
    assert np.isfinite(expected), f"reference for {name} produced {expected}"
    assert got == pytest.approx(expected, rel=1e-7, abs=1e-9), (
        f"{name}: library={got!r} reference={expected!r} diff={got - expected!r}"
    )


def test_every_reference_name_resolves():
    missing = sorted(
        name for name in reference_names() if not hasattr(lono_libs.get_metric(name), "__call__")
    )
    assert not missing
