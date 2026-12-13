"""Time series, end to end: twelve weeks of daily values and a forecast.

Run from the repository root:

    python examples/families/timeseries.py

The series carries a slow trend and a weekly wave; the forecast repeats it with
added noise, so the scale-free metrics (MASE, Theil U2) do not rank it the same
way as the absolute error.  Everything below is computed from the live registry.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import lono_libs as lono

_RNG = np.random.default_rng(2024)

STEPS = np.arange(84)
ACTUAL = (
    20.0
    + 0.1 * STEPS
    + 2.0 * np.sin(2.0 * np.pi * STEPS / 7.0)
    + _RNG.normal(scale=0.4, size=STEPS.size)
)
FORECAST = ACTUAL + _RNG.normal(scale=0.6, size=STEPS.size)

INPUTS: dict[str, tuple[Any, Any]] = {
    "ts_mae": (ACTUAL, FORECAST),
    "ts_mase": (ACTUAL, FORECAST),
    "ts_theil_u2": (ACTUAL, FORECAST),
}


def main() -> dict[str, float]:
    """Return every sample metric and its value."""
    return {name: float(lono.get_metric(name)(*pair)) for name, pair in INPUTS.items()}


if __name__ == "__main__":
    for _name, _value in main().items():
        _spec = lono.get_spec(_name)
        _direction = "higher" if _spec.higher_is_better else "lower"
        print(f"{_name:<24}{_value:>10.4f}   {_direction} is better")
