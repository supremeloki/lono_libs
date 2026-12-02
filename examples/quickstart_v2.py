"""LONO 2.x quickstart.

Install the package first, then run from the repository root:

    pip install -e .
    python examples/quickstart_v2.py

The first half only needs NumPy.  The benchmark half needs the ``models`` extra
(``pip install -e ".[models]"``).
"""

from __future__ import annotations

import lono_libs as lono


def describe_catalog() -> None:
    print(f"LONO {lono.__version__}")
    for category in lono.categories():
        print(f"  {category:<14} {len(lono.list_metrics(category))} metrics")
    print(f"  {'total':<14} {len(lono.list_metrics())} metrics\n")


def evaluate_predictions() -> None:
    y_true = [0, 0, 1, 1, 1, 0, 1, 0]
    y_pred = [0, 1, 0, 1, 1, 0, 0, 0]

    scores = lono.evaluate(y_true, y_pred)
    for name in ("accuracy", "f1_macro", "cohens_kappa", "matthews_corrcoef"):
        print(f"  {name:<22} {scores[name]:.4f}")

    spec = lono.get_spec("roc_auc")
    print(f"\n  roc_auc expects kind={spec.kind!r}, higher_is_better={spec.higher_is_better}")


def benchmark_models() -> None:
    from sklearn.datasets import load_breast_cancer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    from lono_libs.evaluation import ModelBenchmark

    data = load_breast_cancer()

    board = ModelBenchmark(
        task="classification",
        models={
            "logistic": LogisticRegression(max_iter=2000),
            "random_forest": RandomForestClassifier(n_estimators=200, random_state=42),
        },
        random_state=42,
    ).run(data.data, data.target)

    print()
    print(board.to_markdown())


if __name__ == "__main__":
    describe_catalog()
    evaluate_predictions()
    try:
        benchmark_models()
    except ImportError as exc:  # pragma: no cover - optional extra
        print(f"\nSkipping the benchmark ({exc}). Install with: pip install -e '.[models]'")
