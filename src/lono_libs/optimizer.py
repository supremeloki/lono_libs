"""The original notebook's composite scorer, promoted to a library class.

The ``Lono.ipynb`` notebook ended with a ``MetricsOptimizer`` that turned the
seven headline metrics into one weighted score per model.  This module keeps
that maths exactly - the same seven reference values, the same per-family
normalisation, the same six weighting schemes, the same ``Mean_Score`` and
``Best_Score`` - and adds a few guard rails so it is safe to call on real data.

The notebook computed the metric it called ``Accuracy`` with
``scipy.stats.pearsonr``.  That is reproduced here by default
(``legacy_accuracy=True``) so numbers stay comparable with old notebooks; pass
``legacy_accuracy=False`` to score discrete predictions by exact agreement
instead.

Two conventions carry over from the notebook and are documented on purpose:

* residuals are ``y_pred - y_true``, not ``y_true - y_pred`` (skewness flips
  sign, kurtosis does not);
* ``MAE`` and ``MSE`` are normalised as ``1 / (1 + value / reference)``, so a
  perfect zero error scores 1.0 and larger error scores lower.

Only NumPy is imported at module level; pandas and matplotlib are imported
inside the printing and plotting methods.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

#: Scores a metric is expected to reach.  Copied from the notebook's
#: ``MetricsOptimizer.reference_values``.
REFERENCE_VALUES: Dict[str, float] = {
    "Accuracy": 0.98,
    "Correlation": 0.98,
    "MAE": 0.01,
    "MSE": 0.01,
    "R2": 1.0,
    "Skewness": 0.0,
    "Kurtosis": 3.0,
}

#: Default ("Balanced") weights, copied from the notebook.
BALANCED_WEIGHTS: Dict[str, float] = {
    "Accuracy": 0.2,
    "Correlation": 0.2,
    "MAE": 0.15,
    "MSE": 0.15,
    "R2": 0.2,
    "Skewness": 0.05,
    "Kurtosis": 0.05,
}

#: The seven weighting schemes of the notebook.
WEIGHT_SCHEMES: Dict[str, Dict[str, float]] = {
    "Balanced": BALANCED_WEIGHTS,
    "Accuracy_Focus": {
        "Accuracy": 0.4,
        "Correlation": 0.1,
        "MAE": 0.1,
        "MSE": 0.1,
        "R2": 0.2,
        "Skewness": 0.05,
        "Kurtosis": 0.05,
    },
    "Error_Focus": {
        "Accuracy": 0.1,
        "Correlation": 0.1,
        "MAE": 0.3,
        "MSE": 0.3,
        "R2": 0.1,
        "Skewness": 0.05,
        "Kurtosis": 0.05,
    },
    "Distribution_Focus": {
        "Accuracy": 0.1,
        "Correlation": 0.1,
        "MAE": 0.1,
        "MSE": 0.1,
        "R2": 0.2,
        "Skewness": 0.2,
        "Kurtosis": 0.2,
    },
    "Correlation_Focus": {
        "Accuracy": 0.1,
        "Correlation": 0.4,
        "MAE": 0.1,
        "MSE": 0.1,
        "R2": 0.2,
        "Skewness": 0.05,
        "Kurtosis": 0.05,
    },
    "R2_Focus": {
        "Accuracy": 0.1,
        "Correlation": 0.1,
        "MAE": 0.1,
        "MSE": 0.1,
        "R2": 0.4,
        "Skewness": 0.1,
        "Kurtosis": 0.1,
    },
    "Error_Distribution": {
        "Accuracy": 0.1,
        "Correlation": 0.1,
        "MAE": 0.2,
        "MSE": 0.2,
        "R2": 0.1,
        "Skewness": 0.15,
        "Kurtosis": 0.15,
    },
}


def _pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 2 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def _skew(residuals: np.ndarray) -> float:
    if residuals.size < 2:
        return float("nan")
    centered = residuals - residuals.mean()
    second = float(np.mean(centered**2))
    if second == 0:
        return 0.0
    return float(np.mean(centered**3) / second**1.5)


def _kurtosis(residuals: np.ndarray) -> float:
    if residuals.size < 4:
        return float("nan")
    centered = residuals - residuals.mean()
    second = float(np.mean(centered**2))
    if second == 0:
        return 0.0
    return float(np.mean(centered**4) / second**2 - 3.0)


class MetricsOptimizer:
    """Score models on seven metrics and combine them with weighted schemes.

    Parameters
    ----------
    reference_values:
        Override the expected value of any metric; missing keys fall back to
        :data:`REFERENCE_VALUES`.
    weights:
        Override the ``Balanced`` scheme only.
    weight_schemes:
        Replace the six schemes wholesale.
    legacy_accuracy:
        When ``True`` (the default) ``Accuracy`` is Pearson correlation, as in
        the notebook.  When ``False`` it is the fraction of identical values,
        which only makes sense for discrete targets.

    Examples
    --------
    >>> import numpy as np
    >>> from lono_libs.optimizer import MetricsOptimizer
    >>> rng = np.random.default_rng(0)
    >>> y = rng.normal(size=200)
    >>> opt = MetricsOptimizer()
    >>> metrics = opt.evaluate_model(y, y + rng.normal(scale=0.1, size=200), "demo")
    >>> scores = opt.calculate_weighted_scores(opt.normalize_metrics(metrics))
    >>> "Best_Score" in scores
    True
    """

    def __init__(
        self,
        reference_values: Optional[Mapping[str, float]] = None,
        weights: Optional[Mapping[str, float]] = None,
        weight_schemes: Optional[Mapping[str, Mapping[str, float]]] = None,
        legacy_accuracy: bool = True,
    ) -> None:
        merged = dict(REFERENCE_VALUES)
        if reference_values:
            merged.update({k: float(v) for k, v in reference_values.items()})
        self.reference_values: Dict[str, float] = merged

        self.weights: Dict[str, float] = dict(BALANCED_WEIGHTS)
        if weights:
            self.weights.update({k: float(v) for k, v in weights.items()})

        if weight_schemes is None:
            self.weight_schemes = {name: dict(scheme) for name, scheme in WEIGHT_SCHEMES.items()}
        else:
            self.weight_schemes = {name: dict(scheme) for name, scheme in weight_schemes.items()}
        self.weight_schemes["Balanced"] = dict(self.weights)

        self.metrics_list: List[str] = list(self.reference_values)
        self.results_list: List[Dict[str, Any]] = []
        self._legacy_accuracy = legacy_accuracy

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    def calculate_metrics(
        self, y_true: Any, y_pred: Any, model_name: str = "Model"
    ) -> Optional[Dict[str, Any]]:
        """Return the notebook's seven metrics for one pair of arrays.

        ``Accuracy`` is Pearson correlation when ``legacy_accuracy`` is true,
        otherwise exact agreement.  Residuals are ``y_pred - y_true``, matching
        the notebook.
        """
        true = np.asarray(y_true, dtype=float).ravel()
        pred = np.asarray(y_pred, dtype=float).ravel()
        if true.shape != pred.shape:
            raise ValueError(f"y_true and y_pred must align, got {true.shape} and {pred.shape}")
        if true.size == 0:
            return None
        try:
            residuals = pred - true
            if self._legacy_accuracy:
                accuracy = _pearson(true, pred)
            else:
                accuracy = float(np.mean(true == pred))
            correlation = _pearson(true, pred)
            mae = float(np.mean(np.abs(residuals)))
            mse = float(np.mean(residuals**2))
            total = float(np.sum((true - true.mean()) ** 2))
            if total == 0:
                r2 = 1.0 if mse == 0 else 0.0
            else:
                r2 = 1.0 - float(np.sum(residuals**2)) / total
            return {
                "Model": model_name,
                "Accuracy": accuracy,
                "Correlation": correlation,
                "MAE": mae,
                "MSE": mse,
                "R2": r2,
                "Skewness": _skew(residuals),
                "Kurtosis": _kurtosis(residuals),
            }
        except Exception as exc:  # pragma: no cover - defensive, mirrors the notebook
            import logging

            logging.getLogger(__name__).warning("Error calculating metrics: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Combination
    # ------------------------------------------------------------------
    def normalize_metrics(self, metrics: Mapping[str, Any]) -> Dict[str, Any]:
        """Map each metric onto roughly ``0..1`` where 1 is the reference."""
        normalized: Dict[str, Any] = {}
        for metric, value in metrics.items():
            if metric == "Model":
                normalized[metric] = value
                continue
            if metric not in self.reference_values:
                continue
            reference = self.reference_values[metric]
            numeric = float(value)
            if not np.isfinite(numeric):
                normalized[metric] = 0.0
            elif metric in ("MAE", "MSE"):
                normalized[metric] = 1.0 / (1.0 + numeric / reference)
            elif metric == "Kurtosis":
                normalized[metric] = 1.0 - abs(numeric - reference) / reference
            elif metric == "Skewness":
                normalized[metric] = 1.0 - abs(numeric - reference)
            else:
                normalized[metric] = numeric / reference
        return normalized

    def calculate_weighted_scores(self, normalized_metrics: Mapping[str, Any]) -> Dict[str, Any]:
        """Score one normalised model under every scheme, plus mean and best."""
        scores: Dict[str, Any] = {"Model": normalized_metrics.get("Model")}
        for scheme_name, weights in self.weight_schemes.items():
            score = 0.0
            for metric in self.metrics_list:
                score += float(normalized_metrics.get(metric, 0.0)) * weights[metric]
            scores[scheme_name] = score
        scheme_scores = [float(score) for name, score in scores.items() if name != "Model"]
        scores["Mean_Score"] = float(np.mean(scheme_scores)) if scheme_scores else 0.0
        scores["Best_Score"] = float(max(scheme_scores)) if scheme_scores else 0.0
        return scores

    def evaluate_model(
        self, y_true: Any, y_pred: Any, model_name: str = "Model"
    ) -> Optional[Dict[str, Any]]:
        """Compute metrics for a model and remember them for reporting."""
        metrics = self.calculate_metrics(y_true, y_pred, model_name)
        if metrics:
            self.results_list.append(metrics)
        return metrics

    def rank(self) -> List[Tuple[str, float, float]]:
        """Return ``(model, best_score, mean_score)``, best first."""
        ranked = []
        for metrics in self.results_list:
            scores = self.calculate_weighted_scores(self.normalize_metrics(metrics))
            ranked.append(
                (
                    str(scores["Model"]),
                    float(scores["Best_Score"]),
                    float(scores["Mean_Score"]),
                )
            )
        return sorted(ranked, key=lambda item: item[1], reverse=True)

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------
    def create_spider_plot(self, metrics: Mapping[str, Any], ax: Any = None) -> Any:
        """Draw one model's normalised metrics on a polar axis."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection="polar"))
        normalized = self.normalize_metrics(metrics)
        values = [float(normalized[metric]) for metric in self.metrics_list]
        angles = np.linspace(0, 2 * np.pi, len(self.metrics_list), endpoint=False)
        closed_values = np.concatenate((values, [values[0]]))
        angles = np.concatenate((angles, [angles[0]]))
        ax.plot(angles, closed_values, "o-", linewidth=2, label=str(metrics.get("Model", "Model")))
        ax.fill(angles, closed_values, alpha=0.15)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(self.metrics_list)
        ax.set_ylim(0, 1.05)
        ax.set_title(str(metrics.get("Model", "Model")))
        return ax

    def plot_top_models(self, n: int = 3) -> Any:
        """Spider plots for the ``n`` best models, each with a reference ring."""
        import matplotlib.pyplot as plt

        if not self.results_list:
            return None
        scored = []
        for metrics in self.results_list:
            scores = self.calculate_weighted_scores(self.normalize_metrics(metrics))
            scored.append((scores["Best_Score"], metrics, scores))
        scored.sort(key=lambda item: item[0], reverse=True)
        top = scored[: max(1, n)]

        fig, axes = plt.subplots(
            1, len(top), figsize=(len(top) * 6, 6), subplot_kw=dict(projection="polar")
        )
        if len(top) == 1:
            axes = [axes]
        angles = np.linspace(0, 2 * np.pi, len(self.metrics_list), endpoint=False)
        angles = np.concatenate((angles, [angles[0]]))
        for axis, (_, metrics, scores) in zip(axes, top):
            self.create_spider_plot(metrics, axis)
            axis.set_title(f"{scores['Model']}\nBest Score: {scores['Best_Score']:.4f}")
            axis.plot(
                angles, np.ones(len(angles)), "--", color="gray", alpha=0.75, label="Reference"
            )
            axis.legend(loc="upper right", bbox_to_anchor=(0.1, 0.1))
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------
    def print_results(self) -> None:
        """Print the metric table, the score table and the top three models."""
        if not self.results_list:
            print("No results to display")
            return
        import pandas as pd

        table = pd.DataFrame(self.results_list)
        print("\nBasic Metrics:")
        print("=" * 100)
        print(table[["Model"] + self.metrics_list].round(4).to_string(index=False))
        print("=" * 100)

        scores = [
            self.calculate_weighted_scores(self.normalize_metrics(metrics))
            for metrics in self.results_list
        ]
        print("\nWeighted Scores by Scheme:")
        print("=" * 100)
        print(pd.DataFrame(scores).round(4).to_string(index=False))
        print("=" * 100)

        print("\nTop 3 Models:")
        for model, best, mean in self.rank()[:3]:
            print("-" * 80)
            print(f"Model: {model}")
            print(f"Best Score: {best:.4f}")
            print(f"Mean Score: {mean:.4f}")
        print("-" * 80)

    def print_best_metrics(self) -> None:
        """Print the best model per metric, per scheme, and overall."""
        if not self.results_list:
            print("No results to display")
            return
        normalized = [self.normalize_metrics(metrics) for metrics in self.results_list]
        print("\nBest Model for Each Metric:")
        print("=" * 80)
        for metric in self.metrics_list:
            best_index = int(np.argmax([float(row.get(metric, 0.0)) for row in normalized]))
            row = normalized[best_index]
            print(f"{metric:<15} | Model: {row['Model']:<20} | Score: {float(row[metric]):>8.4f}")

        scores = [self.calculate_weighted_scores(row) for row in normalized]
        print("\nBest Model for Each Weighting Scheme:")
        print("=" * 80)
        for scheme in self.weight_schemes:
            best_index = int(np.argmax([float(row[scheme]) for row in scores]))
            print(
                f"{scheme:<20} | Model: {scores[best_index]['Model']:<20} | "
                f"Score: {float(scores[best_index][scheme]):>8.4f}"
            )

        overall = max(scores, key=lambda row: row["Best_Score"])
        print("\nOverall Best Model:")
        print("=" * 80)
        print(f"Model: {overall['Model']}")
        print(f"Best Score: {overall['Best_Score']:.4f}")
        print(f"Mean Score: {overall['Mean_Score']:.4f}")


__all__ = [
    "BALANCED_WEIGHTS",
    "MetricsOptimizer",
    "REFERENCE_VALUES",
    "WEIGHT_SCHEMES",
]
