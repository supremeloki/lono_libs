"""Agreement, end to end: six raters scoring twelve items on a five-point scale.

Run from the repository root:

    python examples/families/agreement.py

Each row is one item and each column one rater.  Most raters agree exactly and
a few are one point off, so the nominal coefficient is low while the ordinal
and absolute-agreement coefficients are high - the three numbers are not
interchangeable.  Everything below is computed from the live registry.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import lono_libs as lono

_RNG = np.random.default_rng(2024)

_BASE = _RNG.integers(1, 6, 12)
RATINGS = np.column_stack(
    [np.clip(_BASE + _RNG.integers(-1, 2, _BASE.size), 1, 5) for _ in range(6)]
)

INPUTS: dict[str, tuple[Any, Any]] = {
    "fleiss_kappa": (RATINGS, RATINGS),
    "krippendorff_alpha_ordinal": (RATINGS, RATINGS),
    "icc_2_k_absolute": (RATINGS, RATINGS),
}


def main() -> dict[str, float]:
    """Return every sample metric and its value."""
    return {name: float(lono.get_metric(name)(*pair)) for name, pair in INPUTS.items()}


if __name__ == "__main__":
    for _name, _value in main().items():
        _spec = lono.get_spec(_name)
        _direction = "higher" if _spec.higher_is_better else "lower"
        print(f"{_name:<28}{_value:>10.4f}   {_direction} is better")
