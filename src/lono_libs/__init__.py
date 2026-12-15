"""LONO — the metrics engine for machine learning.

Version 2 turns the original evaluation notebook into a catalog-driven library:
ten metric families, one thousand documented metrics, a registry with search,
a model benchmark that produces leaderboards, and a compatibility layer for the
1.x class-based API.

Quick start
-----------
>>> import lono_libs as lono
>>> lono.mae([1, 2, 3], [1, 3, 4])
1.0
>>> lono.get_metric("roc_auc")([0, 1, 1, 0], [0.1, 0.9, 0.8, 0.2])
1.0
>>> len(lono.list_metrics())
1000
"""

from __future__ import annotations

from typing import Any, Dict, List

from . import registry
from .evaluation import (  # noqa: E402
    Evaluator as RegistryEvaluator,
)
from .evaluation import (
    ModelBenchmark,
    compare,
    detect_task,
    evaluate,
    evaluate_metrics,
)
from .registry import (
    Category,
    all_specs,
    assert_catalog,
    categories,
    category_counts,
    get_metric,
    get_spec,
    has_metric,
    list_metrics,
    search,
)
from .types import (
    CATEGORIES,
    INPUT_KINDS,
    MetricError,
    MetricResult,
    MetricSpec,
    UnknownMetricError,
)

__version__ = "2.2.0"

# Importing the families registers all metrics.
from . import metrics  # noqa: E402,F401

__all__: List[str] = [
    "CATEGORIES",
    "INPUT_KINDS",
    "Category",
    "Evaluator",
    "MetricError",
    "MetricResult",
    "MetricSpec",
    "ModelBenchmark",
    "RegistryEvaluator",
    "UnknownMetricError",
    "__version__",
    "all_specs",
    "assert_catalog",
    "categories",
    "category_counts",
    "compare",
    "detect_task",
    "evaluate",
    "evaluate_metrics",
    "get_all_metrics",
    "get_metric",
    "get_spec",
    "has_metric",
    "list_metrics",
    "metric_info",
    "metrics",
    "registry",
    "search_metrics",
    "search",
]

# Expose every metric as a top-level function, mirroring the 1.x ergonomics.
for _spec in registry.all_specs():
    globals()[_spec.name] = _spec.fn
    __all__.append(_spec.name)


def search_metrics(query: str, category: str | None = None) -> List[MetricSpec]:
    """Search metric names, formulas and tags."""

    return search(query, category=category)


def metric_info(name: str) -> MetricSpec:
    """Return the specification of one metric (alias of :func:`get_spec`)."""

    return get_spec(name)


def get_all_metrics() -> Dict[str, Any]:
    """Legacy registry: ``display name -> metric class``.

    The 1.x pipeline (``UnifiedRunner``) expects a mapping of class-based
    metrics.  The classes still live in :mod:`lono_libs.classification` and
    :mod:`lono_libs.regression`; this helper exposes them without importing
    the modules for users of the 2.x registry API.
    """

    from . import classification, regression

    metrics_map: Dict[str, Any] = {}
    for module in (classification, regression):
        for name in getattr(module, "__all__", []):
            metrics_map[name] = getattr(module, name)
    return metrics_map


# ---------------------------------------------------------------------------
# Legacy (1.x) API, imported lazily to keep ``import lono_libs`` fast.
# ---------------------------------------------------------------------------
_LAZY = {
    "Accuracy": ("classification", "Accuracy"),
    "BalancedAccuracy": ("classification", "BalancedAccuracy"),
    "CohensKappa": ("classification", "CohensKappa"),
    "ConfusionMatrix": ("classification", "ConfusionMatrix"),
    "F1Score": ("classification", "F1Score"),
    "LogLoss": ("classification", "LogLoss"),
    "MatthewsCorrelationCoefficient": ("classification", "MatthewsCorrelationCoefficient"),
    "Precision": ("classification", "Precision"),
    "Recall": ("classification", "Recall"),
    "ROCAUC": ("classification", "ROCAUC"),
    "ROC_AUC": ("classification", "ROCAUC"),
    "Correlation": ("regression", "Correlation"),
    "Kurtosis": ("regression", "Kurtosis"),
    "MAE": ("regression", "MAE"),
    "MSE": ("regression", "MSE"),
    "R2Score": ("regression", "R2Score"),
    "Skewness": ("regression", "Skewness"),
    "Evaluator": ("core.evaluator", "Evaluator"),
    "ScoreAggregator": ("core.scoring", "ScoreAggregator"),
    "MetricsOptimizer": ("optimizer", "MetricsOptimizer"),
    "IMetric": ("core", "IMetric"),
    "BestResultFinder": ("best_result", "BestResultFinder"),
    "SummaryReportGenerator": ("summary_reports", "SummaryReportGenerator"),
    "ReportingGenerator": ("reporting", "ReportingGenerator"),
    "VisualizationGenerator": ("visualization", "VisualizationGenerator"),
    "UnifiedRunner": ("unified_runner", "UnifiedRunner"),
    "create_polynomial_features": ("data_prep", "create_polynomial_features"),
    "apply_standard_scaler": ("data_prep", "apply_standard_scaler"),
    "preprocess_data": ("data_prep", "preprocess_data"),
    "get_preprocessing_pipeline": ("data_prep", "get_preprocessing_pipeline"),
    "get_classification_models": ("models", "get_classification_models"),
    "get_regression_models": ("models", "get_regression_models"),
    "create_model_instance": ("models", "create_model_instance"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module_name, attribute = target
    try:
        module = importlib.import_module(f".{module_name}", __name__)
    except ModuleNotFoundError as exc:
        # A top-level name that imports cleanly on a bare install is part of the
        # promise; when it cannot, say which extra closes the gap instead of
        # leaving the caller to read a stack trace.
        missing = exc.name or "a third-party package"
        raise ImportError(
            f"{name} needs {missing!r}, which the base install does not carry. "
            "Install it with `pip install lono_libs[models]`."
        ) from exc
    except ImportError as exc:
        # A module that pulls other public names can fail deeper in; keep the
        # name the caller asked for and carry the inner reason.
        raise ImportError(f"{name} could not be imported: {exc}") from exc
    value = getattr(module, attribute)
    globals()[name] = value
    __all__.append(name)
    return value


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(_LAZY))
