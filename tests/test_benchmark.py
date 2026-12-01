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
