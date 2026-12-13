"""The small public helpers that the 1.x pipeline and the CLI depend on.

``ScoreAggregator``, ``lono_libs.evaluation.report``, the abstract
``IMetric`` base class and ``validate_spec`` each carry rules that no metric
test reaches: a zero weight, a negative score, a missing model, a malformed
spec.  They are cheap to test and they fail loudly in a user's run when wrong.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import lono_libs
from lono_libs.core._base_metric import IMetric
from lono_libs.core.scoring import IMetric as ScoringProtocol
from lono_libs.core.scoring import ScoreAggregator
from lono_libs.evaluation.report import (
    format_table,
    leaderboard_markdown,
    markdown_report,
    to_frame,
)
from lono_libs.types import MetricResult, MetricSpec, validate_spec


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
class _Metric:
    def __init__(
        self,
        *,
        higher_is_better: bool = True,
        weight: float = 1.0,
        target: float | None = None,
    ) -> None:
        self.name = "dummy"
        self.is_higher_better = higher_is_better
        self.weight = weight
        self.target_score = target

    def calculate(self, y_true, y_pred):  # pragma: no cover - protocol only
        return 0.0

    def calculate_from_proba(self, y_true, y_pred_proba):  # pragma: no cover
        return 0.0


def test_the_dummy_metrics_satisfy_both_protocols():
    metric = _Metric()
    assert isinstance(metric, ScoringProtocol)


def test_the_weighted_average_ignores_unknown_and_weightless_metrics():
    aggregator = ScoreAggregator(
        {
            "kept": _Metric(weight=2.0),
            "zero": _Metric(weight=0.0),
        }
    )
    score = aggregator.calculate_weighted_average(
        [
            {"metric_name": "kept", "Testing Score": 0.5},
            {"metric_name": "zero", "Testing Score": 1.0},
            {"metric_name": "absent", "Testing Score": 1.0},
        ]
    )
    assert score == pytest.approx(0.5)


def test_a_lower_is_better_score_is_inverted():
    aggregator = ScoreAggregator({"loss": _Metric(higher_is_better=False)})
    assert aggregator.calculate_weighted_average(
        [{"metric_name": "loss", "Testing Score": 1.0}]
    ) == pytest.approx(0.5)


def test_a_negative_lower_is_better_score_contributes_zero():
    aggregator = ScoreAggregator({"loss": _Metric(higher_is_better=False)})
    assert (
        aggregator.calculate_weighted_average([{"metric_name": "loss", "Testing Score": -2.0}])
        == 0.0
    )


def test_an_empty_result_list_scores_zero():
    assert ScoreAggregator({}).calculate_weighted_average([]) == 0.0


def test_score_difference_and_relative_improvement():
    aggregator = ScoreAggregator({})
    assert aggregator.calculate_score_difference(0.9, 0.7) == pytest.approx(0.2)
    assert aggregator.calculate_relative_improvement(0.0, 0.0, True) == 0.0
    assert aggregator.calculate_relative_improvement(0.0, 1.0, True) == float("inf")
    assert aggregator.calculate_relative_improvement(0.5, 0.75, True) == pytest.approx(0.5)
    assert aggregator.calculate_relative_improvement(0.5, 0.25, False) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# The abstract 1.x base class
# ---------------------------------------------------------------------------
def test_the_abstract_base_class_cannot_be_instantiated():
    with pytest.raises(TypeError):
        IMetric()  # type: ignore[abstract]


def test_a_complete_subclass_can_be_instantiated():
    class Half(IMetric):
        name = "half"

        def calculate(self, y_true, y_pred):
            return 0.5

        def calculate_from_proba(self, y_true, y_pred_proba):
            return 0.5

        def get_params(self):
            return {"name": self.name}

    metric = Half()
    assert metric.calculate([1], [1]) == 0.5
    assert metric.calculate_from_proba([1], [[1.0]]) == 0.5
    assert metric.get_params() == {"name": "half"}
    assert metric.target_score is None


# ---------------------------------------------------------------------------
# Specification validation
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def spec() -> MetricSpec:
    return lono_libs.get_spec("mae")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"name": "has space"}, "invalid metric name"),
        ({"name": "UPPER"}, "lowercase"),
        ({"category": "nope"}, "unknown category"),
        ({"kind": "nope"}, "unknown input kind"),
        ({"formula": "   "}, "has no formula"),
        ({"higher_is_better": "yes"}, "higher_is_better"),
        ({"fn": 3}, "not callable"),
        ({"tier": "nope"}, "unknown tier"),
    ],
)
def test_a_malformed_spec_is_rejected(spec, change, message):
    with pytest.raises(ValueError, match=message):
        validate_spec(replace(spec, **change))


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------
class _Board:
    def __init__(self, best=None) -> None:
        self._best = best

    def best(self):
        return self._best

    def to_markdown(self) -> str:
        return "| model | score |\n|---|---|\n| forest | 90.0 |"


class _Best:
    model = "forest"
    score = 90.0


def test_format_table_of_nothing_is_empty():
    assert format_table([]) == ""


def test_format_table_uses_the_first_row_keys_and_formats_floats():
    text = format_table([{"model": "a", "score": 0.5}])
    assert "model" in text and "score" in text
    assert "0.5000" in text


def test_format_table_honours_an_explicit_column_order_and_missing_keys():
    text = format_table([{"model": "a"}], columns=["score", "model"])
    assert text.splitlines()[0].startswith("score")


def test_leaderboard_markdown_delegates_to_the_board():
    assert leaderboard_markdown(_Board(_Best())) == _Board().to_markdown()


def test_markdown_report_names_the_best_model():
    text = markdown_report(_Board(_Best()), title="Run")
    assert text.startswith("# Run")
    assert "`forest`" in text and "90.0/100" in text


def test_markdown_report_without_a_best_model_still_lists_the_table():
    text = markdown_report(_Board(), title="Run")
    assert "Best model" not in text
    assert "## Leaderboard" in text


def test_to_frame_converts_metric_results():
    frame = to_frame([MetricResult("mae", "regression", 1.0, False, "mean |e|")])
    assert list(frame.columns) == ["name", "category", "value", "higher_is_better", "formula"]
    assert frame.loc[0, "name"] == "mae"


# ---------------------------------------------------------------------------
# Run as a module
# ---------------------------------------------------------------------------
def test_python_dash_m_runs_the_cli(monkeypatch, capsys):
    import runpy

    monkeypatch.setattr("sys.argv", ["lono", "info", "mae"])
    with pytest.raises(SystemExit) as excinfo:
        runpy.run_module("lono_libs", run_name="__main__")
    assert excinfo.value.code == 0
    assert "mae" in capsys.readouterr().out


def test_the_module_dir_lists_the_lazy_names():
    assert "UnifiedRunner" in dir(lono_libs)
    assert np.isfinite(lono_libs.get_metric("mae")([1, 2], [1, 2]))
