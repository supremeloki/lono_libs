"""Clustering, end to end: three separated blobs with three misassigned labels.

Run from the repository root:

    python examples/families/clustering.py

The partition is close to perfect, so the silhouette and the Davies-Bouldin
index are strong and the adjusted Rand index is high but not one.  Everything
below is computed from the live registry.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import lono_libs as lono

_RNG = np.random.default_rng(2024)

# Three blobs twenty points wide, then three points handed to the wrong group.
FEATURES = np.vstack([_RNG.normal(centre, 0.35, (20, 2)) for centre in (0.0, 6.0, 12.0)])
TRUTH = np.repeat([0, 1, 2], 20)
PREDICTED = TRUTH.copy()
PREDICTED[[3, 25, 44]] = [1, 2, 0]

INPUTS: dict[str, tuple[Any, Any]] = {
    "silhouette_score": (FEATURES, TRUTH),
    "adjusted_rand_index": (TRUTH, PREDICTED),
    "davies_bouldin_score": (FEATURES, TRUTH),
}


def main() -> dict[str, float]:
    """Return every sample metric and its value."""
    return {name: float(lono.get_metric(name)(*pair)) for name, pair in INPUTS.items()}


if __name__ == "__main__":
    for _name, _value in main().items():
        _spec = lono.get_spec(_name)
        _direction = "higher" if _spec.higher_is_better else "lower"
        print(f"{_name:<24}{_value:>10.4f}   {_direction} is better")
