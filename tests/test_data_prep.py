"""The preprocessing helpers (and the pipeline they build) do what they say.

``data_prep`` was at 26% coverage: the polynomial transform existed only for the
1.x pipeline, and nothing checked that the train/test frames keep their index
and column names or that a pipeline with no steps is refused.
"""

from __future__ import annotations

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from lono_libs.data_prep import (
    apply_standard_scaler,
    create_polynomial_features,
    get_preprocessing_pipeline,
    preprocess_data,
)


@pytest.fixture()
def frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "z": [0.5, 1.5, 2.5, 3.5]})
    test = pd.DataFrame({"x": [5.0, 6.0], "z": [4.5, 5.5]}, index=[10, 11])
    return train, test


def test_polynomial_features_keep_the_row_index_and_name_the_columns(frames) -> None:
    train, test = frames
    train_poly, test_poly = create_polynomial_features(train, test, degree=2)
    assert list(train_poly.index) == list(train.index)
    assert list(test_poly.index) == [10, 11]
    assert "x^2" in train_poly.columns and "x z" in train_poly.columns
    assert list(train_poly.columns) == list(test_poly.columns)
    assert train_poly.shape == (4, 5)
    assert test_poly.shape == (2, 5)


def test_standard_scaler_centres_the_training_frame(frames) -> None:
    train, test = frames
    scaled_train, scaled_test = apply_standard_scaler(train, test)
    assert scaled_train.shape == train.shape
    assert list(scaled_test.columns) == list(test.columns)
    assert abs(float(scaled_train["x"].mean())) < 1e-12
    assert abs(float(scaled_train["x"].std(ddof=0)) - 1.0) < 1e-12


def test_preprocess_data_composes_both_steps(frames) -> None:
    train, test = frames
    processed_train, processed_test = preprocess_data(train, test, degree=2)
    assert processed_train.shape == (4, 5)
    assert processed_test.shape == (2, 5)
    assert list(processed_train.columns) == list(processed_test.columns)


def test_a_pipeline_needs_at_least_one_step() -> None:
    with pytest.raises(ValueError) as excinfo:
        get_preprocessing_pipeline(scale_features=False)
    assert "at least one" in str(excinfo.value)


def test_a_pipeline_can_scale_only() -> None:
    pipeline = get_preprocessing_pipeline()
    assert isinstance(pipeline, Pipeline)
    assert [name for name, _ in pipeline.steps] == ["scaler"]


def test_every_requested_step_is_in_order() -> None:
    pipeline = get_preprocessing_pipeline(impute_strategy="mean", polynomial_degree=3)
    assert [name for name, _ in pipeline.steps] == ["imputer", "poly", "scaler"]


def test_a_degree_of_one_alone_is_not_a_step() -> None:
    # A first-degree polynomial is the identity, so asking for it alone leaves
    # nothing to do and the helper says so instead of returning a no-op.
    with pytest.raises(ValueError):
        get_preprocessing_pipeline(polynomial_degree=1, scale_features=False)
