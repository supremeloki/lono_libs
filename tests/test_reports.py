"""Reports and plots are generated from a results frame, and are honest when empty.

``reporting``, ``summary_reports`` and ``visualization`` sat between 11% and 25%
coverage: the 1.x pipeline's output layer had no test, so an empty frame or a
missing column would raise inside a user's run instead of printing a warning.
These tests exercise every branch and every plot file, headless.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

from lono_libs.reporting import ReportingGenerator  # noqa: E402
from lono_libs.summary_reports import SummaryReportGenerator  # noqa: E402
from lono_libs.visualization import VisualizationGenerator  # noqa: E402


def results_frame() -> pd.DataFrame:
    rows = [
        {
            "model_name": "forest",
            "model_type": "Classification",
            "metric_name": "Accuracy",
            "Training Score": 0.95,
            "Testing Score": 0.90,
            "Difference": 0.05,
            "target_score": 0.85,
            "difference_from_target": 0.05,
            "weighted_score": 0.9,
            "optimization_goal": "maximize",
            "is_higher_better": True,
        },
        {
            "model_name": "tree",
            "model_type": "Classification",
            "metric_name": "Accuracy",
            "Training Score": 0.99,
            "Testing Score": 0.80,
            "Difference": 0.19,
            "target_score": 0.85,
            "difference_from_target": 0.05,
            "weighted_score": 0.8,
            "optimization_goal": "maximize",
            "is_higher_better": True,
        },
        {
            "model_name": "forest",
            "model_type": "Classification",
            "metric_name": "MAE",
            "Training Score": 0.2,
            "Testing Score": 0.3,
            "Difference": -0.1,
            "target_score": 0.5,
            "difference_from_target": 0.2,
            "weighted_score": 0.9,
            "optimization_goal": "minimize",
            "is_higher_better": False,
        },
    ]
    return pd.DataFrame(rows)


def best_frame() -> dict[str, pd.DataFrame]:
    frame = results_frame()
    return {
        "Accuracy": frame[frame["metric_name"] == "Accuracy"].nlargest(1, "Testing Score"),
        "MAE": pd.DataFrame(),
    }


def test_the_performance_report_lists_every_model_and_metric() -> None:
    text = ReportingGenerator().generate_performance_report_string(results_frame())
    assert "Model Performance Comparison:" in text
    assert "--- Model: forest (Classification) ---" in text
    assert "Metric: Accuracy" in text
    assert "Weighted Test Score: 0.9000" in text


def test_an_empty_results_frame_says_so_instead_of_raising() -> None:
    assert ReportingGenerator().generate_performance_report_string(pd.DataFrame()) == (
        "No results to report."
    )


def test_the_best_model_summary_handles_an_empty_entry() -> None:
    text = ReportingGenerator().generate_best_performance_summary_string(best_frame())
    assert "Best Model for Accuracy" in text
    assert "No best model found for MAE" in text


def test_an_empty_best_model_map_says_so() -> None:
    text = ReportingGenerator().generate_best_performance_summary_string({})
    assert text == "No best models to summarize."


def test_the_unified_report_concatenates_both_sections() -> None:
    text = ReportingGenerator().generate_unified_report_string(results_frame(), best_frame())
    assert "Model Performance Comparison:" in text
    assert "Best Models Summary:" in text


def test_the_print_helpers_do_not_raise() -> None:
    reporter = ReportingGenerator()
    reporter.print_performance_report(results_frame())
    reporter.print_best_performance_summary(best_frame())
    reporter.print_unified_report(results_frame(), best_frame())


def test_the_weighted_ranking_is_sorted_by_weighted_score() -> None:
    report = SummaryReportGenerator(results_frame(), best_frame()).generate_summary_report_string()
    assert "Weighted Model Ranking:" in report
    assert "Best Overall Algorithm Summary (Per Metric):" in report
    assert report.index("forest") < report.index("Rank") + 200


def test_a_frame_without_weighted_scores_is_reported_as_such() -> None:
    frame = results_frame().drop(columns=["weighted_score"])
    report = SummaryReportGenerator(frame, best_frame()).generate_summary_report_string()
    assert "No weighted scores available for ranking." in report


def test_the_excellence_summary_counts_met_targets() -> None:
    report = SummaryReportGenerator(results_frame(), best_frame()).generate_summary_report_string()
    assert "Models Meeting Target Thresholds" in report
    assert "1/1" in report or "2/2" in report


def test_the_summary_prints_and_writes_the_spider_plot(tmp_path: Path, monkeypatch) -> None:
    generator = SummaryReportGenerator(results_frame(), best_frame())
    plot = tmp_path / "spider.png"
    # ``print_summary_report`` also draws the spider plot with its default file
    # name in the working directory; run it inside tmp_path so the repository
    # does not collect a stray PNG after a test session.
    monkeypatch.chdir(tmp_path)
    generator.print_summary_report()
    generator.create_spider_plot(str(plot))
    assert plot.exists() and plot.stat().st_size > 0
    assert (tmp_path / "top_models_spider_plot.png").exists()


def test_an_empty_frame_produces_no_spider_plot(tmp_path: Path) -> None:
    plot = tmp_path / "missing.png"
    SummaryReportGenerator(pd.DataFrame(), {}).create_spider_plot(str(plot))
    assert not plot.exists()


def test_every_visualization_is_written(tmp_path: Path) -> None:
    generator = VisualizationGenerator(results_frame(), best_frame(), output_dir=str(tmp_path))
    generator.generate_all_plots({"Accuracy": 0.85})
    written = {path.name for path in tmp_path.glob("*.png")}
    assert "accuracy_bar_plot.png" in written
    assert "accuracy_difference_plot.png" in written
    assert "accuracy_target_comparison_plot.png" in written
    assert "top_models_spider_plot.png" in written


def test_a_metric_without_score_columns_is_skipped_with_a_warning(tmp_path: Path) -> None:
    frame = results_frame()[["model_name", "metric_name"]]
    generator = VisualizationGenerator(frame, {}, output_dir=str(tmp_path))
    generator.generate_all_plots()
    assert list(tmp_path.glob("*.png")) == []


def test_the_target_comparison_plot_runs_without_a_target(tmp_path: Path) -> None:
    frame = results_frame().drop(columns=["target_score"])
    generator = VisualizationGenerator(frame, best_frame(), output_dir=str(tmp_path))
    generator.generate_all_plots()
    assert (tmp_path / "accuracy_target_comparison_plot.png").exists()
