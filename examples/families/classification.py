"""Classification, end to end: forty cases, six of them misclassified.

Run from the repository root:

    python examples/families/classification.py

Everything below is computed from the live registry, so a metric that changes
changes this table instead of leaving a stale number in the documentation.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import lono_libs as lono

# Twenty healthy and twenty positive cases; the model misses three of each, so
# accuracy and the macro F1 disagree with the balanced score.
TRUTH = np.array([0] * 20 + [1] * 20)
PREDICTED = TRUTH.copy()
PREDICTED[[2, 7, 15, 23, 29, 34]] = 1 - PREDICTED[[2, 7, 15, 23, 29, 34]]

INPUTS: dict[str, tuple[Any, Any]] = {
    "accuracy": (TRUTH, PREDICTED),
    "f1_macro": (TRUTH, PREDICTED),
    "matthews_corrcoef": (TRUTH, PREDICTED),
}


def main() -> dict[str, float]:
    """Return every sample metric and its value."""
    return {name: float(lono.get_metric(name)(*pair)) for name, pair in INPUTS.items()}


if __name__ == "__main__":
    for _name, _value in main().items():
        _spec = lono.get_spec(_name)
        _direction = "higher" if _spec.higher_is_better else "lower"
        print(f"{_name:<24}{_value:>10.4f}   {_direction} is better")
