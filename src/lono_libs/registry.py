"""The LONO metric registry.

Every public metric is registered exactly once.  The registry powers lookup by
name, search by keyword, category listings, documentation generation and the
contract test-suite that executes all registered metrics.

Example
-------
>>> from lono_libs import get_metric, list_metrics
>>> list_metrics("distance")[:3]
['canberra_distance', 'chebyshev_distance', 'cosine_distance']
>>> get_metric("mae")([1, 2, 3], [1, 3, 4])
1.0
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from ._utils import check_metric_inputs
from .types import (
    CATEGORIES,
    INPUT_KINDS,
    MetricSpec,
    UnknownMetricError,
    validate_spec,
)

_REGISTRY: Dict[str, MetricSpec] = {}

_CATEGORY_SIZE = 100


def _public_wrapper(
    name: str, formula: str, fn: Callable[..., Any], kind: str
) -> Callable[..., Any]:
    """Give every metric a uniform, documented public callable.

    The wrapper is also the one place where inputs are checked: every family
    gets the same alignment, emptiness and NaN rules instead of the four that
    used ``check_pair`` getting them and the rest silently truncating.
    """

    def wrapper(y_true: Any, y_pred: Any, **kwargs: Any) -> Any:
        check_metric_inputs(name, kind, y_true, y_pred)
        return fn(y_true, y_pred, **kwargs)

    wrapper.__name__ = name
    wrapper.__qualname__ = name
    wrapper.__doc__ = f"{formula}\n\nParameters\n----------\ny_true, y_pred : array-like\n    Inputs for this metric (see ``lono_libs.INPUT_KINDS``).\n**kwargs\n    Metric-specific options."
    wrapper.__module__ = "lono_libs"
    setattr(wrapper, "__wrapped_metric__", fn)
    return wrapper


def register(spec: MetricSpec) -> MetricSpec:
    """Register a fully built :class:`MetricSpec`."""

    validate_spec(spec)
    existing = _REGISTRY.get(spec.name)
    if existing is not None:
        raise ValueError(
            f"duplicate metric {spec.name!r} (already registered in {existing.category})"
        )
    _REGISTRY[spec.name] = spec
    return spec


def metric(
    name: str,
    category: str,
    formula: str,
    *,
    kind: str,
    higher_is_better: bool = True,
    tier: str = "core",
    tags: Sequence[str] = (),
    notes: str = "",
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator form of :func:`register`.

    >>> @metric("half", "regression", "x / 2", kind="continuous")
    ... def half(y_true, y_pred):
    ...     return 0.5
    """

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        register(
            MetricSpec(
                name=name,
                category=category,
                formula=formula,
                kind=kind,
                higher_is_better=higher_is_better,
                fn=_public_wrapper(name, formula, fn, kind),
                tier=tier,
                tags=tuple(tags),
                notes=notes,
            )
        )
        return fn

    return decorator


class Category:
    """Small builder used by the category modules.

    It gives each family a default ``kind`` and default metric direction so a
    definition stays a single readable line.
    """

    def __init__(self, name: str, *, kind: str, higher_is_better: bool = True) -> None:
        if name not in CATEGORIES:
            raise ValueError(f"unknown category {name!r}")
        if kind not in INPUT_KINDS:
            raise ValueError(f"unknown input kind {kind!r}")
        self.name = name
        self.kind = kind
        self.higher_is_better = higher_is_better

    def add(
        self,
        name: str,
        formula: str,
        fn: Callable[..., Any],
        *,
        kind: Optional[str] = None,
        higher_is_better: Optional[bool] = None,
        tier: str = "core",
        tags: Sequence[str] = (),
        notes: str = "",
    ) -> MetricSpec:
        return register(
            MetricSpec(
                name=name,
                category=self.name,
                formula=formula,
                kind=kind or self.kind,
                higher_is_better=(
                    self.higher_is_better if higher_is_better is None else higher_is_better
                ),
                fn=_public_wrapper(name, formula, fn, kind or self.kind),
                tier=tier,
                tags=tuple(tags),
                notes=notes,
            )
        )

    def metric(
        self, name: str, formula: str, **options: Any
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.add(name, formula, fn, **options)
            return fn

        return decorator


def get_metric(name: str) -> Callable[..., Any]:
    """Return the callable registered under ``name``."""

    try:
        return _REGISTRY[name].fn
    except KeyError as exc:  # pragma: no cover - exercised in tests
        raise UnknownMetricError(name) from exc


def get_spec(name: str) -> MetricSpec:
    """Return the full :class:`MetricSpec` for ``name``."""

    try:
        return _REGISTRY[name]
    except KeyError as exc:  # pragma: no cover - exercised in tests
        raise UnknownMetricError(name) from exc


def has_metric(name: str) -> bool:
    return name in _REGISTRY


def all_specs(category: Optional[str] = None) -> List[MetricSpec]:
    """All specs, optionally limited to one category, sorted by name."""

    if category is not None and category not in CATEGORIES:
        raise ValueError(f"unknown category {category!r}")
    specs = [spec for spec in _REGISTRY.values() if category is None or spec.category == category]
    return sorted(specs, key=lambda s: (s.category, s.name))


def list_metrics(category: Optional[str] = None) -> List[str]:
    """Sorted metric names, optionally limited to one category."""

    return [spec.name for spec in all_specs(category)]


def categories() -> List[str]:
    """The ten public categories that currently contain metrics."""

    present = {spec.category for spec in _REGISTRY.values()}
    return [c for c in CATEGORIES if c in present]


def category_counts() -> Dict[str, int]:
    counts: Dict[str, int] = {name: 0 for name in CATEGORIES}
    for spec in _REGISTRY.values():
        counts[spec.category] += 1
    return counts


def search(query: str, *, category: Optional[str] = None) -> List[MetricSpec]:
    """Case-insensitive search over names, formulas, tags and notes."""

    pattern = re.compile(re.escape(query.strip()), re.IGNORECASE)
    results = []
    for spec in all_specs(category):
        haystack = " ".join([spec.name, spec.formula, spec.notes, " ".join(spec.tags)])
        if pattern.search(haystack):
            results.append(spec)
    return results


def assert_catalog(
    *, per_category: int = _CATEGORY_SIZE, categories_expected: Iterable[str] = CATEGORIES
) -> None:
    """Ensure the catalog has the promised shape.

    Called by ``lono_libs.metrics`` at import time and by the test-suite, so a
    missing or duplicated definition cannot ship silently.
    """

    expected = list(categories_expected)
    counts = category_counts()
    missing = [c for c in expected if counts[c] == 0]
    if missing:
        raise RuntimeError(f"empty metric categories: {missing}")
    wrong = {c: counts[c] for c in expected if counts[c] != per_category}
    if wrong:
        raise RuntimeError(f"each category must contain {per_category} metrics; got {wrong}")
    total = sum(counts[c] for c in expected)
    if total != per_category * len(expected):
        raise RuntimeError(f"expected {per_category * len(expected)} metrics, got {total}")


def snapshot() -> List[Dict[str, Any]]:
    """Serialisable catalog, used by the CLI and the docs builder."""

    return [spec.as_dict() for spec in all_specs()]


def clear() -> None:
    """Drop every registration.  Intended for tests only."""

    _REGISTRY.clear()
