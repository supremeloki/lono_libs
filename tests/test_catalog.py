"""The catalog contract: ten families, one hundred metrics each."""

from __future__ import annotations

import json

import pytest

import lono_libs as lono
from lono_libs.types import CATEGORIES, INPUT_KINDS


def test_catalog_has_ten_families():
    assert lono.categories() == list(CATEGORIES)
    assert len(lono.categories()) == 10


@pytest.mark.parametrize("category", CATEGORIES)
def test_each_family_has_one_hundred_metrics(category):
    names = lono.list_metrics(category)
    assert len(names) == 100
    assert len(set(names)) == 100


def test_total_is_one_thousand():
    assert len(lono.list_metrics()) == 1000
    assert sum(lono.category_counts().values()) == 1000


def test_names_are_unique_across_categories():
    names = lono.list_metrics()
    assert len(names) == len(set(names))


def test_names_and_formulas_are_well_formed():
    for spec in lono.all_specs():
        assert spec.name == spec.name.lower()
        assert spec.name.replace("_", "").isalnum()
        assert spec.formula.strip()
        assert spec.higher_is_better in (True, False)
        assert spec.kind in INPUT_KINDS
        assert callable(spec.fn)


def test_snapshot_is_json_serialisable():
    payload = json.dumps(lono.registry.snapshot())
    assert len(json.loads(payload)) == 1000


def test_documented_metric_helpers():
    metrics = lono.get_all_metrics()
    assert set(metrics) == {
        "Accuracy",
        "BalancedAccuracy",
        "CohensKappa",
        "ConfusionMatrix",
        "F1Score",
        "LogLoss",
        "MatthewsCorrelationCoefficient",
        "Precision",
        "Recall",
        "ROCAUC",
        "Correlation",
        "Kurtosis",
        "MAE",
        "MSE",
        "R2Score",
        "Skewness",
    }


def test_assert_catalog_runs_at_import():
    lono.assert_catalog()
