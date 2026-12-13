"""Probability, end to end: three-class probabilities from a softmax model.

Run from the repository root:

    python examples/families/probability.py

Everything below is computed from the live registry, so a metric that changes
changes this table instead of leaving a stale number in the documentation.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import lono_libs as lono

_RNG = np.random.default_rng(2024)

# Twenty cases per class, with the true-class logit lifted so the model is
# better than chance but never certain: log loss, Brier and calibration error
# then each say something different.
TRUTH = np.repeat([0, 1, 2], 20)
_LOGITS = _RNG.normal(size=(TRUTH.size, 3))
_LOGITS[np.arange(TRUTH.size), TRUTH] += 2.2
_SHIFTED = np.exp(_LOGITS - _LOGITS.max(axis=1, keepdims=True))
PROBABILITIES = _SHIFTED / _SHIFTED.sum(axis=1, keepdims=True)

INPUTS: dict[str, tuple[Any, Any]] = {
    "log_loss": (TRUTH, PROBABILITIES),
    "brier_macro": (TRUTH, PROBABILITIES),
    "ece_10": (TRUTH, PROBABILITIES),
}


def main() -> dict[str, float]:
    """Return every sample metric and its value."""
    return {name: float(lono.get_metric(name)(*pair)) for name, pair in INPUTS.items()}


if __name__ == "__main__":
    for _name, _value in main().items():
        _spec = lono.get_spec(_name)
        _direction = "higher" if _spec.higher_is_better else "lower"
        print(f"{_name:<24}{_value:>10.4f}   {_direction} is better")
