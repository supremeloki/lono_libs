"""Deterministic fixtures, one per registered input kind.

The catalog declares the shape each metric needs via ``MetricSpec.kind``.  The
contract test walks the whole catalog and asks this module for a matching pair
of arrays, so a metric that changes its expectations cannot silently break the
suite.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

SEED = 2024


def _rng() -> np.random.Generator:
    return np.random.default_rng(SEED)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)


def fixture(kind: str) -> Tuple[Any, Any]:
    """Return ``(y_true, y_pred)`` for one input kind."""

    rng = _rng()
    if kind == "labels":
        truth = rng.integers(0, 2, 80)
        prediction = truth.copy()
        flip = rng.choice(80, 15, replace=False)
        prediction[flip] = 1 - prediction[flip]
        return truth, prediction
    if kind == "multilabel":
        truth = (rng.random((50, 5)) < 0.4).astype(int)
        prediction = truth.copy()
        flip = rng.random(truth.shape) < 0.15
        prediction[flip] = 1 - prediction[flip]
        return truth, prediction
    if kind in ("multilabel_wide", "multilabel_wide_ranked"):
        # Five labels cannot separate a cutoff of ten from the whole list: every
        # ``@10`` metric would silently be a label-wide measure.  Twelve labels
        # leave room above the cutoffs.  The plain variant keeps hard indicators
        # for the classification coefficients, the ranked variant carries graded
        # scores with a few deliberate ties for the ranking coefficients.
        truth = (rng.random((60, 12)) < 0.3).astype(int)
        truth[truth.sum(axis=1) == 0, 0] = 1
        if kind == "multilabel_wide":
            prediction = truth.copy()
            flip = rng.random(truth.shape) < 0.15
            prediction[flip] = 1 - prediction[flip]
            return truth, prediction
        scores = rng.random((60, 12)) + truth * 1.5
        scores[rng.random(scores.shape) < 0.05] = 1.5
        return truth, scores
    if kind == "scores":
        # A signal strong enough to saturate every cutoff would make the whole
        # ranking family read 1.0: with the positives always on top, precision,
        # recall, MRR and ERR at any k all equal one and prove nothing.  The
        # weights below leave the list genuinely mixed, so each cutoff has to
        # return the value its own definition gives.
        truth = rng.integers(0, 2, 80)
        return truth, rng.normal(size=80) + truth * 0.2
    if kind == "proba":
        truth = rng.integers(0, 3, 80)
        logits = rng.normal(size=(80, 3)) + np.eye(3)[truth] * 1.5
        return truth, _softmax(logits)
    if kind == "continuous":
        truth = rng.gamma(2.0, 1.0, 80) + 0.1
        return truth, np.maximum(truth + rng.normal(scale=0.4, size=80), 1e-3)
    if kind == "series":
        truth = np.cumsum(rng.normal(scale=0.3, size=80)) + 10.0
        return truth, np.maximum(truth + rng.normal(scale=0.4, size=80), 1e-3)
    if kind == "vectors":
        return rng.gamma(2.0, 1.0, 40) + 0.1, rng.gamma(2.0, 1.0, 40) + 0.1
    if kind == "strings":
        return "the quick brown fox jumps", "the quick brown cat jumps"
    if kind == "discrete":
        truth = rng.integers(0, 5, 120)
        prediction = truth.copy()
        change = rng.choice(120, 30, replace=False)
        prediction[change] = rng.integers(0, 5, 30)
        return truth, prediction
    if kind == "ratings":
        return rng.integers(0, 5, size=(50, 4)), rng.integers(0, 5, size=(50, 4))
    if kind == "binary_ratings":
        # Kuder-Richardson coefficients are defined for dichotomous items only.
        truth = rng.integers(0, 2, size=(50, 4))
        prediction = truth.copy()
        flip = rng.random(truth.shape) < 0.2
        prediction[flip] = 1 - prediction[flip]
        return truth, prediction
    if kind == "features_labels":
        centers = np.array([[0.0, 0.0, 0.0], [6.0, 1.0, -1.0], [-4.0, 5.0, 2.0]])
        labels = rng.integers(0, 3, 60)
        return centers[labels] + rng.normal(scale=1.0, size=(60, 3)), labels
    if kind == "clusters":
        truth = rng.integers(0, 3, 80)
        prediction = truth.copy()
        change = rng.choice(80, 25, replace=False)
        prediction[change] = rng.integers(0, 3, 25)
        return truth, prediction
    if kind == "distribution_real":
        truth = rng.normal(size=60)
        params = np.column_stack(
            [truth + rng.normal(scale=0.3, size=60), np.abs(rng.normal(size=60)) + 0.5]
        )
        return truth, params
    if kind == "distribution_positive":
        truth = np.abs(rng.normal(size=60)) + 0.2
        params = np.column_stack([truth * 1.2, np.abs(rng.normal(size=60)) + 0.3])
        return truth, params
    if kind == "distribution_unit":
        truth = rng.random(60) * 0.8 + 0.1
        return truth, np.column_stack([np.full(60, 2.0), np.full(60, 3.0)])
    if kind == "distribution_count":
        truth = rng.poisson(4, 60).astype(float)
        params = np.column_stack([truth + 1.0, np.abs(rng.normal(size=60)) + 0.2])
        return truth, params
    if kind == "intervals":
        truth = rng.normal(size=60)
        return truth, np.column_stack([truth - 1.0, truth + 1.0])
    if kind == "samples":
        truth = rng.normal(size=40)
        return truth, truth[:, None] + rng.normal(scale=1.0, size=(40, 30))
    raise ValueError(f"no fixture for input kind {kind!r}")


def binaryClass() -> Tuple[np.ndarray, np.ndarray]:
    """A small, fixed binary problem used by golden tests."""

    return np.array([0, 0, 1, 1, 1, 0, 1, 0]), np.array([0, 1, 0, 1, 1, 0, 0, 0])


def regression_pair() -> Tuple[np.ndarray, np.ndarray]:
    return np.array([3.0, -0.5, 2.0, 7.0]), np.array([2.5, 0.0, 2.0, 8.0])


def cluster_pair() -> Tuple[np.ndarray, np.ndarray]:
    centers = np.array([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]])
    truth = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    rng = np.random.default_rng(7)
    points = centers[truth] + rng.normal(scale=0.3, size=(truth.size, 2))
    return points, truth


KIND_FIXTURES: Dict[str, Any] = {}
