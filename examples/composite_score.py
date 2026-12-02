"""Composite scoring with the six schemes of the original notebook.

Run with ``python examples/composite_score.py``.  Evaluating and ranking need
only NumPy; the printing helpers use pandas and matplotlib when they are
installed.
"""

from __future__ import annotations

import numpy as np

from lono_libs.optimizer import MetricsOptimizer


def main() -> None:
    rng = np.random.default_rng(42)
    y_true = rng.normal(40, 8, 500)

    predictions = {
        "close": y_true + rng.normal(0, 1.5, y_true.size),
        "noisy": y_true + rng.normal(0, 4.0, y_true.size),
        "biased": y_true * 1.05 + 2.0,
    }

    optimizer = MetricsOptimizer()
    for name, y_pred in predictions.items():
        optimizer.evaluate_model(y_true, y_pred, name)

    optimizer.print_results()
    optimizer.print_best_metrics()

    for model, best, mean in optimizer.rank():
        print(f"{model:<8} best={best:.4f} mean={mean:.4f}")


if __name__ == "__main__":
    main()
