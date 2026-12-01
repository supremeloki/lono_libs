"""Tests for the registry: lookup, search, validation and errors."""

from __future__ import annotations

import pytest

import lono_libs as lono
from lono_libs.types import MetricSpec, UnknownMetricError


def test_get_metric_returns_callable():
    metric = lono.get_metric("mae")
    assert callable(metric)
    assert metric([1, 2], [1, 3]) == 0.5


def test_get_spec_has_documentation():
    spec = lono.get_spec("mae")
    assert spec.category == "regression"
    assert spec.formula
    assert "y_true" in metric_doc(spec)


def metric_doc(spec: MetricSpec) -> str:
    return spec.fn.__doc__ or ""


def test_unknown_metric_raises():
    with pytest.raises(UnknownMetricError):
        lono.get_metric("definitely_not_a_metric")
    with pytest.raises(UnknownMetricError):
        lono.get_spec("definitely_not_a_metric")


def test_search_is_case_insensitive():
    results = lono.search_metrics("KAPPA")
    assert results
    haystack = " ".join(f"{spec.name} {spec.formula} {spec.notes}" for spec in results).lower()
    assert "kappa" in haystack


def test_search_respects_category():
    results = lono.search_metrics("distance", category="distance")
    assert results
    assert all(spec.category == "distance" for spec in results)


def test_unknown_category_is_rejected():
    with pytest.raises(ValueError):
        lono.list_metrics("does-not-exist")


def test_duplicate_registration_is_rejected():
    with pytest.raises(ValueError):
        lono.registry.register(
            MetricSpec(
                name="mae",
                category="regression",
                formula="duplicate",
                kind="continuous",
                higher_is_better=False,
                fn=lambda a, b: 0.0,
            )
        )


def test_invalid_spec_is_rejected():
    with pytest.raises(ValueError):
        lono.registry.register(
            MetricSpec(
                name="NotLowercase",
                category="regression",
                formula="x",
                kind="continuous",
                higher_is_better=True,
                fn=lambda a, b: 0.0,
            )
        )
