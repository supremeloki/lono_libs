"""Information, end to end: one discrete signal and a noisy copy of it.

Run from the repository root:

    python examples/families/information.py

``B`` is ``A`` with one step of noise, so mutual information is well above zero
and the normalized variation of information stays below one.  Everything below
is computed from the live registry.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import lono_libs as lono

_RNG = np.random.default_rng(2024)

A = _RNG.integers(0, 4, 120)
B = (A + _RNG.integers(0, 2, A.size)) % 4

INPUTS: dict[str, tuple[Any, Any]] = {
    "mutual_information": (A, B),
    "info_variation": (A, B),
    "conditional_entropy_x_given_y": (A, B),
}


def main() -> dict[str, float]:
    """Return every sample metric and its value."""
    return {name: float(lono.get_metric(name)(*pair)) for name, pair in INPUTS.items()}


if __name__ == "__main__":
    for _name, _value in main().items():
        _spec = lono.get_spec(_name)
        _direction = "higher" if _spec.higher_is_better else "lower"
        print(f"{_name:<32}{_value:>10.4f}   {_direction} is better")
