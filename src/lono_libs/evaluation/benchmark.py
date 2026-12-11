"""Benchmarking utilities: fit many models, score them and rank them.

The notebook that inspired LONO compared ~30 estimators over ~17 metrics and
picked the one with the best composite score.  :class:`ModelBenchmark` keeps
that workflow but makes it reproducible: metrics are looked up by name in the
catalog, every score is normalised to 0-100, and the result is a sorted
leaderboard you can print, export to JSON or turn into a Markdown table.

Example
-------
>>> from lono_libs.evaluation import ModelBenchmark
>>> bench = ModelBenchmark(task="classification", cv=3, random_state=0)
>>> board = bench.run(X, y)
>>> board.top(3)
[LeaderboardRow(rank=1, model='LogisticRegression', score=97.4, ...), ...]
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .. import registry

__all__ = [
    "Leaderboard",
    "LeaderboardRow",
    "ModelBenchmark",
    "ModelScore",
    "default_metric_names",
    "score_to_100",
]

# Metrics where a *lower* value is better even though the registry already
# knows the direction; kept for readability in reports.
_DEFAULT_CLASSIFICATION = [
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "matthews_corrcoef",
    "cohens_kappa",
]
_DEFAULT_REGRESSION = [
    "r2_score",
    "explained_variance_score",
    "mae",
    "mse",
    "rmse",
    "median_absolute_error",
    "mape",
]
_DEFAULT_RANKING = ["ndcg_at_10", "mrr_at_10", "precision_at_10", "recall_at_10"]


def default_metric_names(task: str) -> List[str]:
    """Return a small, robust metric set for ``task``."""

    if task == "regression":
        return list(_DEFAULT_REGRESSION)
    if task == "ranking":
        return list(_DEFAULT_RANKING)
    return list(_DEFAULT_CLASSIFICATION)


def score_to_100(
    values: Sequence[float],
    higher_is_better: bool = True,
) -> List[float]:
    """Normalise metric values to 0-100 within a set of models.

    Normalisation is min-max based.  When every model has the same value the
    metric is uninformative and every model receives 100, so a constant metric
    cannot distort the ranking.
    """

    clean = [float(v) if np.isfinite(v) else 0.0 for v in values]
    low, high = min(clean), max(clean)
    if math.isclose(low, high):
        return [100.0 for _ in clean]
    span = high - low
    if higher_is_better:
        return [100.0 * (v - low) / span for v in clean]
    return [100.0 * (high - v) / span for v in clean]


@dataclass
class ModelScore:
    """One fitted estimator and its raw metrics."""

    model: str
    metrics: Dict[str, float]
    fit_seconds: float = 0.0
    predict_seconds: float = 0.0
    error: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "metrics": self.metrics,
            "fit_seconds": self.fit_seconds,
            "predict_seconds": self.predict_seconds,
            "error": self.error,
        }


@dataclass
class LeaderboardRow:
    """A ranked model with normalised scores."""

    rank: int
    model: str
    score: float
    metrics: Dict[str, float]
    scores: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "model": self.model,
            "score": self.score,
            "metrics": self.metrics,
            "scores": self.scores,
        }


@dataclass
class Leaderboard:
    """The full result of a benchmark run."""

    task: str
    rows: List[LeaderboardRow]
    metrics: List[str]
    elapsed: float = 0.0

    def top(self, n: int = 3) -> List[LeaderboardRow]:
        return self.rows[:n]

    def best(self) -> Optional[LeaderboardRow]:
        return self.rows[0] if self.rows else None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "task": self.task,
            "metrics": self.metrics,
            "elapsed": self.elapsed,
            "rows": [row.as_dict() for row in self.rows],
        }

    def to_json(self, path: Optional[str] = None, indent: int = 2) -> str:
        payload = json.dumps(self.as_dict(), indent=indent, sort_keys=False)
        if path is not None:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(payload)
        return payload

    def to_markdown(self) -> str:
        header = "| Rank | Model | Score | " + " | ".join(self.metrics) + " |"
        divider = "|" + "---|" * (len(self.metrics) + 3)
        lines = [header, divider]
        for row in self.rows:
            cells = [str(row.rank), row.model, f"{row.score:.1f}"]
            cells += [f"{row.metrics.get(name, float('nan')):.4g}" for name in self.metrics]
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    def __iter__(self) -> Iterator[Any]:
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)


class ModelBenchmark:
    """Fit, score and rank a collection of estimators.

    Parameters
    ----------
    task:
        ``classification``, ``regression`` or ``ranking``.
    metrics:
        Metric names from the catalog.  Defaults to a compact, robust set.
    models:
        A mapping ``name -> estimator``.  When omitted, the bundled model zoo is
        used (scikit-learn always, boosting libraries when installed).
    test_size:
        Fraction reserved for the hold-out set.
    random_state:
        Seed for the split and for estimators that accept one.
    """

    def __init__(
        self,
        task: str = "classification",
        metrics: Optional[Iterable[str]] = None,
        models: Optional[Dict[str, Any]] = None,
        test_size: float = 0.25,
        random_state: int = 42,
        ignore_errors: bool = True,
    ) -> None:
        self.task = task
        self.metrics = list(metrics) if metrics is not None else default_metric_names(task)
        self.models = models
        self.test_size = test_size
        self.random_state = random_state
        self.ignore_errors = ignore_errors
        self._validate_metrics()

    # -- public API ---------------------------------------------------
    def run(self, X: Any, y: Any, *, cv: int = 0) -> Leaderboard:
        """Fit every model on ``X``/``y`` and return a leaderboard."""

        from sklearn.model_selection import train_test_split

        X = np.asarray(X)
        y = np.asarray(y)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y if self.task == "classification" else None,
        )
        models = self._resolve_models()
        started = time.perf_counter()
        results: List[ModelScore] = []
        for name, estimator in models.items():
            results.append(self._fit_one(name, estimator, X_train, X_test, y_train, y_test))
        elapsed = time.perf_counter() - started
        return self._rank(results, elapsed)

    def evaluate_predictions(self, y_true: Any, y_pred: Any) -> Dict[str, float]:
        """Score an existing prediction pair without fitting anything."""

        return {name: float(registry.get_metric(name)(y_true, y_pred)) for name in self.metrics}

    # -- internals ----------------------------------------------------
    def _validate_metrics(self) -> None:
        missing = [name for name in self.metrics if not registry.has_metric(name)]
        if missing:
            raise ValueError(f"unknown metrics {missing}; use lono_libs.list_metrics() to browse")

    def _resolve_models(self) -> Dict[str, Any]:
        if self.models is not None:
            return dict(self.models)
        from ..models import get_classification_models, get_regression_models

        if self.task == "regression":
            models = get_regression_models()
        else:
            models = get_classification_models()
        # Keep the run fast by default: one seed per family is enough.
        if len(models) > 12:
            models = dict(list(models.items())[:12])
        return models

    def _fit_one(
        self,
        name: str,
        estimator: Any,
        X_train: Any,
        X_test: Any,
        y_train: Any,
        y_test: Any,
    ) -> ModelScore:
        started = time.perf_counter()
        try:
            model = self._clone(estimator)
            model.fit(X_train, y_train)
            fit_seconds = time.perf_counter() - started
            predict_started = time.perf_counter()
            labels, scores = self._predictions(model, X_test)
            predict_seconds = time.perf_counter() - predict_started
            values = self._compute(y_test, labels, scores)
            return ModelScore(name, values, fit_seconds, predict_seconds)
        except Exception as exc:  # noqa: BLE001
            if not self.ignore_errors:
                raise
            return ModelScore(name, {}, error=f"{type(exc).__name__}: {exc}")

    def _clone(self, estimator: Any) -> Any:
        from sklearn.base import clone

        try:
            return clone(estimator)
        except Exception:  # noqa: BLE001 - not a sklearn estimator
            return estimator

    def _predictions(self, model: Any, X: Any) -> Tuple[Any, Any]:
        """Return ``(labels, scores)`` for one fitted estimator.

        ``labels`` always come from ``predict``; ``scores`` are probabilities
        when the estimator exposes them, otherwise the labels themselves.
        """

        labels = model.predict(X)
        scores = labels
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(X)
                if proba.ndim == 2 and proba.shape[1] == 2:
                    scores = proba[:, 1]
                else:
                    scores = proba
            except Exception:  # noqa: BLE001 - some estimators raise
                pass
        return labels, scores

    def _metrics_accept_proba(self) -> bool:
        kind = registry.get_spec(self.metrics[0]).kind if self.metrics else "labels"
        return kind in ("proba", "scores")

    def _compute(self, y_true: Any, labels: Any, scores: Any) -> Dict[str, float]:
        values: Dict[str, float] = {}
        for name in self.metrics:
            try:
                kind = registry.get_spec(name).kind
                prediction = scores if kind in ("proba", "scores") else labels
                value = float(registry.get_metric(name)(y_true, prediction))
            except Exception:  # noqa: BLE001
                if not self.ignore_errors:
                    raise
                continue
            if np.isfinite(value):
                values[name] = value
        return values

    def _rank(self, results: List[ModelScore], elapsed: float) -> Leaderboard:
        usable = [r for r in results if r.metrics]
        if not usable:
            return Leaderboard(self.task, [], self.metrics, elapsed)
        total = {name: 0.0 for name in self.metrics}
        counts = {name: 0 for name in self.metrics}
        normalised: Dict[str, Dict[str, float]] = {r.model: {} for r in usable}
        for name in self.metrics:
            column = [r.metrics.get(name, float("nan")) for r in usable]
            present = [v for v in column if np.isfinite(v)]
            if not present:
                continue
            spec = registry.get_spec(name)
            scaled = score_to_100(present, spec.higher_is_better)
            iterator = iter(scaled)
            for row, value in zip(usable, column):
                if np.isfinite(value):
                    normalised[row.model][name] = next(iterator)
                    total[name] += normalised[row.model][name]
                    counts[name] += 1
        rows = []
        for row in usable:
            metric_scores = normalised[row.model]
            if not metric_scores:
                continue
            composite = float(np.mean(list(metric_scores.values())))
            rows.append(
                LeaderboardRow(
                    rank=0,
                    model=row.model,
                    score=composite,
                    metrics=row.metrics,
                    scores=metric_scores,
                )
            )
        rows.sort(key=lambda r: r.score, reverse=True)
        for position, entry in enumerate(rows, start=1):
            entry.rank = position
        return Leaderboard(self.task, rows, self.metrics, elapsed)
