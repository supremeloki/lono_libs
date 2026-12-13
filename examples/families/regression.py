"""Regression, end to end: a noisy fit of a straight line.

Run from the repository root:

    python examples/families/regression.py

Everything below is computed from the live registry, so a metric that changes
changes this table instead of leaving a stale number in the documentation.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import lono_libs as lono

_RNG = np.random.default_rng(2024)

X = np.linspace(0.0, 10.0, 50)
# y = 2x + 1 with unit-scale noise: R2 stays high while the absolute errors
# stay readable, so the three metrics do not all saturate near one.
TRUTH = 2.0 * X + 1.0
PREDICTED = TRUTH + _RNG.normal(scale=1.2, size=TRUTH.size)

INPUTS: dict[str, tuple[Any, Any]] = {
    "mae": (TRUTH, PREDICTED),
    "rmse": (TRUTH, PREDICTED),
    "r2_score": (TRUTH, PREDICTED),
}


def main() -> dict[str, float]:
    """Return every sample metric and its value."""
    return {name: float(lono.get_metric(name)(*pair)) for name, pair in INPUTS.items()}


if __name__ == "__main__":
    for _name, _value in main().items():
        _spec = lono.get_spec(_name)
        _direction = "higher" if _spec.higher_is_better else "lower"
        print(f"{_name:<24}{_value:>10.4f}   {_direction} is better")
