"""Registry-driven evaluation and model benchmarking (LONO 2.x API)."""

from __future__ import annotations

from .benchmark import (
    Leaderboard,
    LeaderboardRow,
    ModelBenchmark,
    ModelScore,
    default_metric_names,
    score_to_100,
)
from .evaluator import (
    DEFAULT_METRICS,
    Evaluator,
    compare,
    detect_task,
    evaluate,
    evaluate_metrics,
)
from .report import format_table, leaderboard_markdown, markdown_report, to_frame

__all__ = [
    "DEFAULT_METRICS",
    "Evaluator",
    "Leaderboard",
    "LeaderboardRow",
    "ModelBenchmark",
    "ModelScore",
    "compare",
    "default_metric_names",
    "detect_task",
    "evaluate",
    "evaluate_metrics",
    "format_table",
    "leaderboard_markdown",
    "markdown_report",
    "score_to_100",
    "to_frame",
]
