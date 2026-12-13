"""Ranking, end to end: twenty documents, eight of them relevant.

Run from the repository root:

    python examples/families/ranking.py

The scores put most relevant documents on top but not all of them, so the
cutoffs differ from each other.  Everything below is computed from the live
registry.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import lono_libs as lono

# Eight relevant documents out of twenty, with a tie at the top: the nine-point
# document is relevant, the nine-point-one document is not, so a cutoff of one
# cannot be read off the score alone.
RELEVANCE = np.array([1] * 8 + [0] * 12)
SCORES = np.array(
    [
        9.1,
        8.4,
        7.9,
        7.7,
        6.8,
        6.1,
        5.9,
        5.2,
        9.0,
        4.8,
        4.6,
        4.4,
        4.1,
        3.9,
        3.6,
        3.2,
        2.9,
        2.5,
        2.1,
        1.4,
    ]
)

INPUTS: dict[str, tuple[Any, Any]] = {
    "ndcg_at_5": (RELEVANCE, SCORES),
    "mrr_at_5": (RELEVANCE, SCORES),
    "precision_at_5": (RELEVANCE, SCORES),
}


def main() -> dict[str, float]:
    """Return every sample metric and its value."""
    return {name: float(lono.get_metric(name)(*pair)) for name, pair in INPUTS.items()}


if __name__ == "__main__":
    for _name, _value in main().items():
        _spec = lono.get_spec(_name)
        _direction = "higher" if _spec.higher_is_better else "lower"
        print(f"{_name:<24}{_value:>10.4f}   {_direction} is better")
