"""Checks on the arena's own scoring code.

``docs/arena`` is the pre-computation harness for the published page rather than
part of the installable package, so these tests load it by path.  They still run
in CI: a change to the twenty columns, the seven schemes or the catalogue rules
should not land silently.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ARENA = Path(__file__).resolve().parents[2] / "docs" / "arena"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"arena_{name}", ARENA / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolve their own module through sys.modules during exec_module
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def engine():
    pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    return _load("engine")


@pytest.fixture(scope="module")
def catalog():
    return _load("catalog")


def test_the_page_scores_twenty_columns(engine):
    assert len(engine.METRICS) == 20
    keys = [metric["key"] for metric in engine.METRICS]
    assert len(set(keys)) == 20
    sections = [metric["section"] for metric in engine.METRICS if metric["section"]]
    assert sorted(sections) == list(range(1, 17))


def test_the_four_extra_columns_are_labelled_as_added(engine):
    """Only the notebook's sixteen sections may claim to be the notebook's."""
    added = [metric["key"] for metric in engine.METRICS if metric["source"] == "added"]
    assert added == ["RMSE", "MedAE", "ExplVar", "Specificity"]


def test_every_column_has_a_target_and_a_formula(engine):
    for metric in engine.METRICS:
        assert isinstance(metric["target"], (int, float))
        assert metric["formula"].strip()
        assert metric["applies"] in {"both", "regression", "classification"}


def test_seven_schemes_each_weight_exactly_one(engine):
    assert len(engine.SCHEMES) == 7
    notebook_keys = {
        "Accuracy",
        "Correlation",
        "MAE",
        "MSE",
        "R2",
        "Skewness",
        "Kurtosis",
    }
    for name, weights in engine.SCHEMES.items():
        assert set(weights) == notebook_keys, name
        assert sum(weights.values()) == pytest.approx(1.0), name


def test_regression_recall_uses_the_binarised_labels(engine):
    """The old code passed continuous predictions to recall_score and got None."""
    pytest.importorskip("sklearn")
    import numpy as np
    from sklearn.metrics import recall_score

    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    y_pred = np.array([1.2, 1.8, 3.4, 3.6, 5.5, 5.2])
    y_true_class = np.array([0, 0, 0, 1, 1, 1])
    y_pred_class = np.array([0, 0, 1, 1, 1, 1])

    out = engine._regression(y_true, y_pred, y_true_class, y_pred_class, median=3.5)
    assert out["Recall"] == pytest.approx(recall_score(y_true_class, y_pred_class))
    # classification-only columns stay empty instead of inventing a number
    assert out["ROC_AUC"] is None
    assert out["CMAcc"] is None
    assert out["Specificity"] is None


def test_catalogue_is_the_thousand_name_source_list(catalog):
    rows = catalog.load_catalog()
    assert len(rows) == 1000
    assert [row["n"] for row in rows] == list(range(1, 1001))
    assert {row["category"] for row in rows}
    for row in rows:
        assert row["name"].strip()
        assert row["reason"].strip(), row["name"]


def test_catalogue_states_are_exhaustive(catalog):
    pytest.importorskip("sklearn")
    entries = catalog.catalogue_with_states({"Definitely Not An Algorithm"}, set())
    counts = catalog.counts(entries)
    assert sum(counts.values()) == len(entries) == 1000
    assert counts["scored"] == 0
    assert all(entry["reason"] for entry in entries if entry["state"] == "unimplemented")
