"""Core data types shared by the LONO metric registry.

A metric is described by a :class:`MetricSpec`: the callable, the category it
belongs to, the formula it implements and the shape of data it expects.  The
spec is the single source of truth for the public API, the documentation and
the automatic contract tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Tuple

#: The ten public metric families.  Every family contains exactly 100 metrics.
CATEGORIES: Tuple[str, ...] = (
    "classification",
    "regression",
    "ranking",
    "probability",
    "statistics",
    "agreement",
    "distance",
    "information",
    "clustering",
    "timeseries",
)

#: Accepted input shapes.  ``kind`` tells the automatic test-suite (and the
#: documentation generator) which fixture a metric needs.
INPUT_KINDS: Tuple[str, ...] = (
    "labels",  # y_true, y_pred: 1-D class labels
    "multilabel",  # y_true, y_pred: 2-D binary indicator matrix
    "scores",  # y_true: binary labels, y_pred: 1-D scores
    "proba",  # y_true: labels, y_pred: (n, k) probabilities
    "continuous",  # y_true, y_pred: 1-D real values
    "series",  # y_true, y_pred: 1-D time series (``y_train`` optional)
    "vectors",  # y_true, y_pred: two numeric vectors
    "strings",  # y_true, y_pred: two strings
    "discrete",  # two sequences of discrete symbols
    "ratings",  # two raters (1-D) or a (n_subjects, n_raters) matrix
    "binary_ratings",  # the same matrix, but every rating is 0 or 1 (KR-20/21)
    "features_labels",  # y_true: feature matrix, y_pred: cluster labels
    "clusters",  # y_true, y_pred: two cluster-label vectors
    "distribution",  # y_true: values, y_pred: (n, k) distribution parameters
    "distribution_real",  # continuous support
    "distribution_positive",  # positive support
    "distribution_unit",  # support (0, 1)
    "distribution_count",  # non-negative counts
    "intervals",  # y_true: values, y_pred: (n, 2) lower/upper bounds
    "samples",  # y_true: values, y_pred: (n, n_samples) forecast draws
)


@dataclass(frozen=True)
class MetricSpec:
    """Immutable description of one registered metric."""

    name: str
    category: str
    formula: str
    kind: str
    higher_is_better: bool
    fn: Callable[..., Any]
    tier: str = "core"
    tags: Tuple[str, ...] = field(default_factory=tuple)
    notes: str = ""

    def __call__(self, y_true: Any, y_pred: Any, **kwargs: Any) -> Any:
        return self.fn(y_true, y_pred, **kwargs)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "formula": self.formula,
            "kind": self.kind,
            "higher_is_better": self.higher_is_better,
            "tier": self.tier,
            "tags": list(self.tags),
            "notes": self.notes,
        }


class MetricError(ValueError):
    """Raised when a metric receives data it cannot evaluate."""


class UnknownMetricError(KeyError):
    """Raised when a metric name is not present in the registry."""

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        name = self.args[0] if self.args else ""
        return f"Unknown metric {name!r}. Use lono_libs.list_metrics() to browse."


@dataclass(frozen=True)
class MetricResult:
    """A single computed value together with its metadata."""

    name: str
    category: str
    value: float
    higher_is_better: bool
    formula: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "value": self.value,
            "higher_is_better": self.higher_is_better,
            "formula": self.formula,
        }


def validate_spec(spec: MetricSpec) -> None:
    """Fail fast on a malformed metric definition."""

    if not spec.name or not spec.name.replace("_", "").isalnum():
        raise ValueError(f"invalid metric name: {spec.name!r}")
    if spec.name != spec.name.lower():
        raise ValueError(f"metric names must be lowercase: {spec.name!r}")
    if spec.category not in CATEGORIES:
        raise ValueError(f"unknown category {spec.category!r}")
    if spec.kind not in INPUT_KINDS:
        raise ValueError(f"unknown input kind {spec.kind!r} for {spec.name}")
    if not spec.formula or not spec.formula.strip():
        raise ValueError(f"metric {spec.name!r} has no formula")
    if not isinstance(spec.higher_is_better, bool):
        raise ValueError(f"metric {spec.name!r} must declare higher_is_better")
    if not callable(spec.fn):
        raise ValueError(f"metric {spec.name!r} is not callable")
    if spec.tier not in ("core", "variant", "extended"):
        raise ValueError(f"unknown tier {spec.tier!r}")
