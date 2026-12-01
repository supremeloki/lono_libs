"""Metric families.

Importing this package registers every metric in :mod:`lono_libs.registry`.
The ten modules below are the only place where public metrics are defined.
"""

from __future__ import annotations

from ..registry import assert_catalog
from . import (  # noqa: F401
    agreement,
    classification,
    clustering,
    distance,
    information,
    probability,
    ranking,
    regression,
    statistics,
    timeseries,
)

assert_catalog()

__all__ = [
    "agreement",
    "classification",
    "clustering",
    "distance",
    "information",
    "probability",
    "ranking",
    "regression",
    "statistics",
    "timeseries",
]
