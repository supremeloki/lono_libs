"""Distance, end to end: numeric vectors and two strings.

Run from the repository root:

    python examples/families/distance.py

Two distances read the same pair of vectors in different geometry, and the
string distance runs on the edit script of a sentence pair.  Everything below
is computed from the live registry.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import lono_libs as lono

_RNG = np.random.default_rng(2024)

X = _RNG.normal(size=40)
Y = 0.6 * X + _RNG.normal(scale=0.8, size=X.size)

INPUTS: dict[str, tuple[Any, Any]] = {
    "euclidean_distance": (X, Y),
    "cosine_distance": (X, Y),
    "levenshtein_distance": ("the quick brown fox", "the quick brown cat"),
}


def main() -> dict[str, float]:
    """Return every sample metric and its value."""
    return {name: float(lono.get_metric(name)(*pair)) for name, pair in INPUTS.items()}


if __name__ == "__main__":
    for _name, _value in main().items():
        _spec = lono.get_spec(_name)
        _direction = "higher" if _spec.higher_is_better else "lower"
        print(f"{_name:<24}{_value:>10.4f}   {_direction} is better")
