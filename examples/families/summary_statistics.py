"""Statistics, end to end: two measurements that move together.

Run from the repository root:

    python examples/families/statistics.py

Pearson and Spearman answer different questions about the same pair, and the
kurtosis of the input is here so the table is not only about association.
Everything below is computed from the live registry.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import lono_libs as lono

_RNG = np.random.default_rng(2024)

# One variable and a noisy linear copy of it: Pearson and Spearman agree
# closely, which is what a clean monotone relation should look like.
X = _RNG.normal(size=60)
Y = 1.5 * X + _RNG.normal(scale=0.7, size=X.size)

INPUTS: dict[str, tuple[Any, Any]] = {
    "pearson_correlation": (X, Y),
    "spearman_correlation": (X, Y),
    "kurtosis": (X, Y),
}


def main() -> dict[str, float]:
    """Return every sample metric and its value."""
    return {name: float(lono.get_metric(name)(*pair)) for name, pair in INPUTS.items()}


if __name__ == "__main__":
    for _name, _value in main().items():
        _spec = lono.get_spec(_name)
        _direction = "higher" if _spec.higher_is_better else "lower"
        print(f"{_name:<24}{_value:>10.4f}   {_direction} is better")
