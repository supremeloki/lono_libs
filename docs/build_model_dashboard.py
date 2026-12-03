"""Build the interactive model-selection dashboard from a real optimizer run.

The page is not a mock-up.  This script re-runs the notebook's pipeline:

* ``X = randn(1000, 5)`` and ``y = sum(X) + 0.1 * randn(1000)``;
* an 80 / 20 split, then a standard scaler and degree-2 polynomial features;
* every regressor in :func:`lono_libs.models.get_regression_models`;
* the notebook's :class:`lono_libs.optimizer.MetricsOptimizer` for the seven
  reference metrics, the per-family normalisation and the six weight schemes.

The result is embedded in ``docs/model_dashboard_template.html`` and written to
``docs/model-dashboard.html``.  The page recomputes ranks, scheme scores and
custom weights in the browser, so everything stays interactive without a
server.  Run from the repository root:

    python docs/build_model_dashboard.py
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lono_libs import models  # noqa: E402
from lono_libs.optimizer import MetricsOptimizer  # noqa: E402

TEMPLATE = ROOT / "docs" / "model_dashboard_template.html"
PLACEHOLDER = "__LONO_DATA__"

SHORT_NAMES: Dict[str, str] = {
    "GradientBoostingRegressor": "GradBoost",
    "RandomForestRegressor": "RandForest",
    "DecisionTreeRegressor": "DecTree",
    "KNeighborsRegressor": "k-NN",
    "LinearRegression": "Linear",
    "BayesianRidge": "BayesRidge",
    "ElasticNet": "ElasticNet",
    "HuberRegressor": "Huber",
    "DummyRegressor": "Dummy",
}

METRIC_LABEL = {
    "Accuracy": "Accuracy",
    "Correlation": "Correlation",
    "MAE": "MAE",
    "MSE": "MSE",
    "R2": "R\u00b2",
    "Skewness": "Skewness",
    "Kurtosis": "Kurtosis",
}

SCHEME_LABEL = {
    "Balanced": "Balanced",
    "Accuracy_Focus": "Accuracy focus",
    "Error_Focus": "Error focus",
    "Distribution_Focus": "Distribution focus",
    "Correlation_Focus": "Correlation focus",
    "R2_Focus": "R\u00b2 focus",
}


def _version() -> str:
    try:
        return metadata.version("lono_libs")
    except metadata.PackageNotFoundError:
        return "source checkout"


def _short(name: str) -> str:
    return SHORT_NAMES.get(name, name)


def build_run() -> Dict[str, Any]:
    """Score the built-in regressor zoo exactly the way the notebook did."""
    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    warnings.filterwarnings("ignore")

    rng = np.random.default_rng(42)
    X = rng.standard_normal((1000, 5))
    y = np.sum(X, axis=1) + rng.standard_normal(1000) * 0.1

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler().fit(X_train)
    poly = PolynomialFeatures(degree=2, include_bias=False).fit(scaler.transform(X_train))
    X_train_t = poly.transform(scaler.transform(X_train))
    X_test_t = poly.transform(scaler.transform(X_test))

    optimizer = MetricsOptimizer()
    for name, estimator in models.get_regression_models().items():
        estimator.fit(X_train_t, y_train)
        optimizer.evaluate_model(y_test, estimator.predict(X_test_t), name)

    normalized = [optimizer.normalize_metrics(row) for row in optimizer.results_list]
    scores = [optimizer.calculate_weighted_scores(row) for row in normalized]

    mean_order = sorted(
        range(len(normalized)),
        key=lambda index: float(scores[index]["Mean_Score"]),
        reverse=True,
    )
    mean_rank = {
        str(normalized[index]["Model"]): place + 1 for place, index in enumerate(mean_order)
    }

    rows = []
    for metrics, row, score in zip(optimizer.results_list, normalized, scores):
        name = str(row["Model"])
        rows.append(
            {
                "name": name,
                "short": _short(name),
                "raw": {metric: float(metrics[metric]) for metric in optimizer.metrics_list},
                "norm": {metric: float(row[metric]) for metric in optimizer.metrics_list},
                "mean": float(score["Mean_Score"]),
                "best": float(score["Best_Score"]),
                "mean_rank": mean_rank[name],
            }
        )
    rows.sort(key=lambda item: item["mean"], reverse=True)

    winners = {}
    for metric in optimizer.metrics_list:
        best = max(rows, key=lambda item: item["norm"][metric])
        winners[metric] = {
            "model": best["short"],
            "name": best["name"],
            "score": best["norm"][metric],
        }

    schemes = []
    for scheme in optimizer.weight_schemes:
        best_index = max(range(len(scores)), key=lambda index: float(scores[index][scheme]))
        schemes.append(
            {
                "name": scheme,
                "label": SCHEME_LABEL.get(scheme, scheme),
                "weights": {
                    metric: float(optimizer.weight_schemes[scheme][metric])
                    for metric in optimizer.metrics_list
                },
                "winner": str(scores[best_index]["Model"]),
                "winner_short": _short(str(scores[best_index]["Model"])),
                "score": float(scores[best_index][scheme]),
            }
        )

    overall = max(scores, key=lambda score: float(score["Best_Score"]))

    metrics_payload = [
        {
            "key": metric,
            "label": METRIC_LABEL.get(metric, metric),
            "reference": float(optimizer.reference_values[metric]),
        }
        for metric in optimizer.metrics_list
    ]

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "library_version": _version(),
        "dataset": {
            "samples": 1000,
            "features": 5,
            "poly_features": int(X_train_t.shape[1]),
            "train": int(X_train_t.shape[0]),
            "test": int(X_test_t.shape[0]),
            "seed": 42,
        },
        "metrics": metrics_payload,
        "schemes": schemes,
        "models": rows,
        "winners": winners,
        "overall": {
            "model": str(overall["Model"]),
            "short": _short(str(overall["Model"])),
            "mean": float(overall["Mean_Score"]),
            "best": float(overall["Best_Score"]),
        },
    }


def render(payload: Dict[str, Any], template: Path = TEMPLATE) -> str:
    html = template.read_text(encoding="utf-8")
    blob = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).replace("</", "<\\/")
    if PLACEHOLDER not in html:
        raise SystemExit(f"{template} has no {PLACEHOLDER} placeholder")
    return html.replace(PLACEHOLDER, blob)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the interactive model-selection dashboard.")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs" / "model-dashboard.html",
        help="Output HTML path (default: docs/model-dashboard.html).",
    )
    args = parser.parse_args()

    payload = build_run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(payload), encoding="utf-8")
    overall = payload["overall"]
    print(
        f"wrote {args.output} - {len(payload['models'])} models, "
        f"{len(payload['metrics'])} metrics, {len(payload['schemes'])} schemes; "
        f"overall {overall['model']} (mean {overall['mean']:.4f}, best {overall['best']:.4f})"
    )


if __name__ == "__main__":
    main()
