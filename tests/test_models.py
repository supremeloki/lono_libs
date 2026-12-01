"""Tests for the optional model zoo."""

from __future__ import annotations

import pytest

from lono_libs.models import (
    create_model_instance,
    get_classification_models,
    get_regression_models,
    model_names,
)


def test_model_names_are_available():
    assert "LogisticRegression" in model_names("classification")
    assert "LinearRegression" in model_names("regression")


def test_create_classification_model():
    model = create_model_instance("LogisticRegression", "classification", random_state=3)
    assert model.random_state == 3


def test_create_regression_model():
    model = create_model_instance("Ridge", "regression", random_state=3)
    assert model is not None


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        create_model_instance("NotAModel", "classification")


def test_model_zoo_is_instantiable():
    classifiers = get_classification_models()
    regressors = get_regression_models()
    assert len(classifiers) >= 8
    assert len(regressors) >= 8
    assert all(callable(model.fit) for model in classifiers.values())
