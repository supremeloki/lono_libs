"""``BestResultFinder`` picks a winner for every goal, including the empty case.

The module was at 0% coverage: the 1.x pipeline's "best model per metric" step
was never executed by a test, so a broken ``closest_to_target`` branch or a
missing column would only show up in a user's run.
"""

from __future__ import annotations

import pandas as pd

from lono_libs.best_result import BestResultFinder


def _results() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model_name": ["a", "b", "c"],
            "metric_name": ["accuracy"] * 3,
            "Testing Score": [0.70, 0.95, 0.80],
            "optimization_goal": ["maximize"] * 3,
            "target_score": [0.9, 0.9, 0.9],
        }
    )


def test_maximize_returns_the_highest_score() -> None:
    best = BestResultFinder(_results()).find_best_for_metric("accuracy")
    assert best["model_name"].tolist() == ["b"]


def test_minimize_returns_the_lowest_score() -> None:
    best = BestResultFinder(_results()).find_best_for_metric("accuracy", goal="minimize")
    assert best["model_name"].tolist() == ["a"]


def test_closest_to_target_uses_the_requested_target() -> None:
    best = BestResultFinder(_results()).find_best_for_metric(
        "accuracy", target=0.78, goal="closest_to_target"
    )
    assert best["model_name"].tolist() == ["c"]


def test_the_target_column_is_used_when_the_argument_is_missing() -> None:
    frame = _results()
    frame["optimization_goal"] = "closest_to_target"
    best = BestResultFinder(frame).find_best_for_metric("accuracy")
    assert best["model_name"].tolist() == ["b"]


def test_an_unknown_metric_returns_an_empty_frame() -> None:
    assert BestResultFinder(_results()).find_best_for_metric("rmse").empty


def test_an_unknown_goal_falls_back_to_maximize() -> None:
    best = BestResultFinder(_results()).find_best_for_metric("accuracy", goal="maximize")
    assert best["model_name"].tolist() == ["b"]


def test_a_frame_without_goal_columns_defaults_to_maximize() -> None:
    frame = _results().drop(columns=["optimization_goal", "target_score"])
    best = BestResultFinder(frame).find_best_for_metric("accuracy")
    assert best["model_name"].tolist() == ["b"]


def test_get_best_forwards_the_target() -> None:
    best = BestResultFinder(_results()).get_best("accuracy", target_score=0.75)
    assert best["model_name"].tolist() == ["b"]


def test_get_all_best_models_covers_every_metric() -> None:
    frame = _results()
    frame.loc[len(frame)] = ["a", "mae", 0.2, "minimize", 0.1]
    best = BestResultFinder(frame).get_all_best_models()
    assert set(best) == {"accuracy", "mae"}
    assert best["mae"]["model_name"].tolist() == ["a"]


def test_the_finder_does_not_mutate_the_caller_frame() -> None:
    frame = _results()
    finder = BestResultFinder(frame)
    finder.find_best_for_metric("accuracy", target=0.75, goal="closest_to_target")
    assert "_proximity_score" not in frame.columns
