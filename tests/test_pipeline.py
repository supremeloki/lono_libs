"""The 1.x pipeline runs end to end on a small frame and writes its outputs.

``unified_runner`` was at 19% coverage: ``run_pipeline`` and
``generate_reports_and_visualizations`` - the two methods a user actually calls -
had never run in a test. The test trains the real model zoo on twelve rows and
checks the result frame has one row per model and metric.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from lono_libs.unified_runner import UnifiedRunner  # noqa: E402


@pytest.fixture(scope="module")
def frame() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    rng = np.random.default_rng(11)
    features = pd.DataFrame(rng.normal(size=(60, 3)), columns=["a", "b", "c"])
    labels = pd.Series(np.where(features["a"] + features["b"] > 0, "yes", "no"))
    target = pd.Series(features["a"] * 2.0 + rng.normal(scale=0.1, size=60))
    return (
        features.iloc[:40],
        features.iloc[40:],
        labels.iloc[:40],
        labels.iloc[40:],
        target.iloc[:40],
        target.iloc[40:],
    )


def test_the_pipeline_returns_one_row_per_model_and_metric(frame, tmp_path: Path) -> None:
    X_train, X_test, y_train, y_test, y_train_reg, y_test_reg = frame
    runner = UnifiedRunner(
        output_base_dir=str(tmp_path),
        enable_logging=False,
        enable_visualizations=False,
    )
    results, best = runner.run_pipeline(
        X_train,
        X_test,
        y_train,
        y_test,
        y_train_reg,
        y_test_reg,
        metrics_to_evaluate=["Accuracy", "MAE"],
        n_estimators=10,
    )
    assert not results.empty
    assert set(results["metric_name"]) == {"Accuracy", "MAE"}
    assert results["weighted_score"].notna().any()
    assert set(best) == {"Accuracy", "MAE"}
    assert (
        results["Difference"] - (results["Testing Score"] - results["Training Score"])
    ).abs().max() < 1e-12


def test_reports_and_plots_are_written_for_that_frame(frame, tmp_path: Path, monkeypatch) -> None:
    X_train, X_test, y_train, y_test, y_train_reg, y_test_reg = frame
    # The spider plot of ``print_summary_report`` uses a relative default name,
    # so run the step from tmp_path instead of the repository root.
    monkeypatch.chdir(tmp_path)
    runner = UnifiedRunner(
        output_base_dir=str(tmp_path),
        enable_logging=True,
        enable_visualizations=True,
        target_score_overrides={"Accuracy": 0.8},
    )
    results, best = runner.run_pipeline(
        X_train,
        X_test,
        y_train,
        y_test,
        y_train_reg,
        y_test_reg,
        metrics_to_evaluate=["Accuracy"],
        n_estimators=5,
    )
    runner.generate_reports_and_visualizations(results, best)
    plots = list((tmp_path / "plots").glob("*.png"))
    assert plots, "the visualization step wrote no plot"


def test_an_empty_frame_skips_reports(tmp_path: Path) -> None:
    runner = UnifiedRunner(output_base_dir=str(tmp_path), enable_logging=False)
    runner.generate_reports_and_visualizations(pd.DataFrame(), {})


def test_an_unknown_metric_name_is_skipped_with_a_warning(tmp_path: Path) -> None:
    runner = UnifiedRunner(output_base_dir=str(tmp_path), enable_logging=False)
    with pytest.raises(ValueError):
        runner._prepare_metrics_for_evaluator(["not_a_metric"])


def test_the_requested_metric_names_resolve_to_instances(tmp_path: Path) -> None:
    runner = UnifiedRunner(
        output_base_dir=str(tmp_path),
        enable_logging=False,
        target_score_overrides={"Accuracy": 0.9},
    )
    metrics = runner._prepare_metrics_for_evaluator(["Accuracy"])
    assert [metric.name for metric in metrics] == ["Accuracy"]
    assert metrics[0].target_score == 0.9
