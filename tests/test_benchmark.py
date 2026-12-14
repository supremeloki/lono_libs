"""Tests for :class:`lono_libs.evaluation.ModelBenchmark`."""

from __future__ import annotations

import json

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from lono_libs.evaluation import (
    Leaderboard,
    ModelBenchmark,
    default_metric_names,
    markdown_report,
    score_to_100,
)


@pytest.fixture(scope="module")
def dataset():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(180, 4))
    y = (X[:, 0] + X[:, 1] + rng.normal(scale=0.5, size=180) > 0).astype(int)
    return X, y


def test_score_to_100_is_direction_aware():
    assert score_to_100([1, 2, 3], higher_is_better=True) == [0.0, 50.0, 100.0]
    assert score_to_100([1, 2, 3], higher_is_better=False) == [100.0, 50.0, 0.0]
    assert score_to_100([5, 5, 5]) == [100.0, 100.0, 100.0]


def test_benchmark_ranks_models(dataset):
    X, y = dataset
    bench = ModelBenchmark(
        task="classification",
        models={
            "logistic": LogisticRegression(max_iter=1000),
            "stronger": LogisticRegression(C=10.0, max_iter=1000),
        },
    )
    board = bench.run(X, y)
    assert isinstance(board, Leaderboard)
    assert len(board) == 2
    assert [row.rank for row in board] == [1, 2]
    assert board.rows[0].score >= board.rows[1].score
    assert 0.0 <= board.rows[0].score <= 100.0


def test_benchmark_handles_failing_model(dataset):
    X, y = dataset

    class Broken:
        def fit(self, *args, **kwargs):
            raise RuntimeError("boom")

    bench = ModelBenchmark(
        task="classification",
        models={"broken": Broken(), "logistic": LogisticRegression(max_iter=1000)},
    )
    board = bench.run(X, y)
    assert [row.model for row in board] == ["logistic"]


def test_leaderboard_exports_markdown_and_json(dataset, tmp_path):
    X, y = dataset
    board = ModelBenchmark(
        task="classification", models={"logistic": LogisticRegression(max_iter=1000)}
    ).run(X, y)
    table = board.to_markdown()
    assert "| Rank | Model | Score |" in table
    target = tmp_path / "board.json"
    payload = board.to_json(str(target))
    assert json.loads(payload)["task"] == "classification"
    assert target.exists()
    assert markdown_report(board).startswith("# ")


def test_default_metric_names_are_registered():
    import lono_libs as lono

    for task in ("classification", "regression", "ranking"):
        for name in default_metric_names(task):
            assert lono.has_metric(name), f"{task}: {name}"


def test_benchmark_rejects_unknown_metric():
    with pytest.raises(ValueError):
        ModelBenchmark(task="classification", metrics=["not_a_metric"])


def test_model_score_serialises_every_field():
    from lono_libs.evaluation import ModelScore

    score = ModelScore("m", {"accuracy": 0.5}, fit_seconds=0.25, predict_seconds=0.5)
    assert score.as_dict() == {
        "model": "m",
        "metrics": {"accuracy": 0.5},
        "fit_seconds": 0.25,
        "predict_seconds": 0.5,
        "error": None,
    }


def test_leaderboard_top_and_best_on_a_finished_board(dataset):
    X, y = dataset
    board = ModelBenchmark(
        task="classification",
        models={
            "logistic": LogisticRegression(max_iter=1000),
            "stronger": LogisticRegression(C=10.0, max_iter=1000),
        },
    ).run(X, y)
    assert board.top(1) == board.rows[:1]
    assert board.best() is board.rows[0]


def test_empty_leaderboard_has_no_best_row():
    board = Leaderboard(task="classification", rows=[], metrics=["accuracy"])
    assert board.best() is None
    assert board.top(3) == []
    assert len(board) == 0
    assert board.to_markdown().startswith("| Rank | Model | Score | accuracy |")


def test_evaluate_predictions_scores_a_pair_without_fitting(dataset):
    _, y = dataset
    bench = ModelBenchmark(task="classification", metrics=["accuracy", "f1_score"])
    scores = bench.evaluate_predictions(y, y)
    assert scores == {"accuracy": 1.0, "f1_score": 1.0}


def test_ignore_errors_false_re_raises_the_model_failure(dataset):
    X, y = dataset

    class Broken:
        def fit(self, *args, **kwargs):
            raise RuntimeError("boom")

    bench = ModelBenchmark(
        task="classification",
        models={"broken": Broken()},
        ignore_errors=False,
    )
    with pytest.raises(RuntimeError, match="boom"):
        bench.run(X, y)


def test_all_models_failing_yields_an_empty_board(dataset):
    X, y = dataset

    class Broken:
        def fit(self, *args, **kwargs):
            raise RuntimeError("boom")

    bench = ModelBenchmark(task="classification", models={"broken": Broken()})
    board = bench.run(X, y)
    assert board.rows == []
    assert board.best() is None


def test_multiclass_probabilities_are_scored_by_the_proba_metrics():
    """``predict_proba`` returns one column per class; the scores keep all of them.

    A two-class model is flattened to the positive column because every proba
    metric expects a vector there. A three-class model must keep the matrix, or
    ``log_loss`` would see a bare vector and treat class 2 as a probability.
    """

    rng = np.random.default_rng(5)
    X = rng.normal(size=(150, 3))
    y = np.digitize(X[:, 0] + X[:, 1], [-0.5, 0.5])
    bench = ModelBenchmark(
        task="classification",
        metrics=["log_loss"],
        models={"logistic": LogisticRegression(max_iter=1000)},
    )
    board = bench.run(X, y)
    value = board.rows[0].metrics["log_loss"]
    assert np.isfinite(value)
    assert value > 0.0
