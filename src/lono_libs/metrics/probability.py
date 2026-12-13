"""Probability, calibration and distribution metrics: 100 proper scores.

The family answers two questions.  *How good is the probability?*  Log loss,
Brier, focal loss, RPS, spherical score, calibration error and sharpness.
*How good is the forecast distribution?*  Negative log likelihood for twenty
parametric families, CRPS and prediction-interval scores.

Binary, multiclass and one-vs-rest inputs are accepted; probability rows are
clipped away from {0, 1} so every score stays finite.
"""

from __future__ import annotations

import math
from typing import Any, List, Tuple

import numpy as np

from .._utils import safe_div
from ..registry import Category

CAT = Category("probability", kind="proba", higher_is_better=True)
EPS = 1e-12


# ---------------------------------------------------------------------------
# Input preparation
# ---------------------------------------------------------------------------
def _proba(y_true: Any, y_pred: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    yt = np.asarray(y_true).ravel()
    P = np.asarray(y_pred, dtype=float)
    if P.ndim == 1:
        P = np.column_stack([1.0 - P, P])
    if P.ndim != 2 or P.shape[0] != yt.size:
        raise ValueError("probability matrix must be (n_samples, n_classes)")
    classes = np.unique(yt)
    idx = np.searchsorted(classes, yt).astype(int)
    idx = np.clip(idx, 0, P.shape[1] - 1)
    return yt, P, idx


def _binary(y_true: Any, y_pred: Any) -> Tuple[np.ndarray, np.ndarray]:
    yt, P, idx = _proba(y_true, y_pred)
    if P.shape[1] == 2:
        p = P[:, 1]
        y = (idx == 1).astype(float)
    else:
        p = P[:, -1]
        y = (idx == P.shape[1] - 1).astype(float)
    return y, np.clip(p, EPS, 1.0 - EPS)


def _onehot(y_true: Any, y_pred: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    yt, P, idx = _proba(y_true, y_pred)
    Y = np.zeros_like(P)
    Y[np.arange(idx.size), idx] = 1.0
    return Y, np.clip(P, EPS, 1.0), idx


def _confidence(y_true: Any, y_pred: Any) -> Tuple[np.ndarray, np.ndarray]:
    yt, P, idx = _proba(y_true, y_pred)
    conf = np.max(P, axis=1)
    correct = (np.argmax(P, axis=1) == idx).astype(float)
    return np.clip(conf, EPS, 1.0 - EPS), correct


def _bin_indices(values: np.ndarray, n_bins: int, strategy: str = "width") -> List[np.ndarray]:
    values = np.asarray(values, dtype=float)
    if strategy == "width":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        idx = np.clip(np.digitize(values, edges[1:-1], right=False), 0, n_bins - 1)
        return [np.where(idx == b)[0] for b in range(n_bins)]
    order = np.argsort(values, kind="mergesort")
    return [chunk for chunk in np.array_split(order, n_bins) if chunk.size]


def _calibration(y_true: Any, y_pred: Any, n_bins: int, strategy: str, power: float | str) -> float:
    conf, correct = _confidence(y_true, y_pred)
    total = conf.size
    gaps = []
    weights = []
    for group in _bin_indices(conf, n_bins, strategy):
        if group.size == 0:
            continue
        weight = group.size / total
        gaps.append(abs(float(np.mean(conf[group]) - np.mean(correct[group]))))
        weights.append(weight)
    if not gaps:
        return 0.0
    gaps_arr = np.asarray(gaps)
    weights_arr = np.asarray(weights)
    if power == 1.0:
        return float(np.sum(weights_arr * gaps_arr))
    if power == "max":
        return float(np.max(gaps_arr))
    return float(np.sqrt(np.sum(weights_arr * gaps_arr**2)))


# ---------------------------------------------------------------------------
# Proper scoring rules
# ---------------------------------------------------------------------------
def log_loss(y_true: Any, y_pred: Any, eps: float = EPS) -> float:
    _, P, idx = _proba(y_true, y_pred)
    picked = np.clip(P[np.arange(idx.size), idx], eps, 1.0)
    return float(-np.mean(np.log(picked)))


def log_loss_smoothed(y_true: Any, y_pred: Any, smoothing: float = 0.1) -> float:
    Y, P, idx = _onehot(y_true, y_pred)
    k = P.shape[1]
    target = (1.0 - smoothing) * Y + smoothing / k
    return float(-np.mean(np.sum(target * np.log(np.clip(P, EPS, 1.0)), axis=1)))


def focal_loss(y_true: Any, y_pred: Any, gamma: float = 2.0) -> float:
    _, P, idx = _proba(y_true, y_pred)
    p = np.clip(P[np.arange(idx.size), idx], EPS, 1.0)
    return float(-np.mean((1.0 - p) ** gamma * np.log(p)))


def brier_score(y_true: Any, y_pred: Any) -> float:
    Y, P, idx = _onehot(y_true, y_pred)
    return float(np.mean(np.sum((P - Y) ** 2, axis=1)))


def brier_binary(y_true: Any, y_pred: Any) -> float:
    y, p = _binary(y_true, y_pred)
    return float(np.mean((p - y) ** 2))


def brier_macro(y_true: Any, y_pred: Any) -> float:
    Y, P, idx = _onehot(y_true, y_pred)
    return float(np.mean(np.mean((P - Y) ** 2, axis=0)))


def brier_reliability(y_true: Any, y_pred: Any, n_bins: int = 10) -> float:
    y, p = _binary(y_true, y_pred)
    total = p.size
    value = 0.0
    for group in _bin_indices(p, n_bins):
        if group.size == 0:
            continue
        value += group.size / total * (np.mean(p[group]) - np.mean(y[group])) ** 2
    return float(value)


def brier_resolution(y_true: Any, y_pred: Any, n_bins: int = 10) -> float:
    y, p = _binary(y_true, y_pred)
    total = p.size
    base = float(np.mean(y))
    value = 0.0
    for group in _bin_indices(p, n_bins):
        if group.size == 0:
            continue
        value += group.size / total * (np.mean(y[group]) - base) ** 2
    return float(value)


def brier_uncertainty(y_true: Any, y_pred: Any) -> float:
    y, _ = _binary(y_true, y_pred)
    base = float(np.mean(y))
    return float(base * (1.0 - base))


def brier_skill_score(y_true: Any, y_pred: Any) -> float:
    y, p = _binary(y_true, y_pred)
    reference = float(np.mean((y - np.mean(y)) ** 2))
    return float(1.0 - safe_div(np.mean((p - y) ** 2), reference))


def ranked_probability_score(y_true: Any, y_pred: Any) -> float:
    Y, P, idx = _onehot(y_true, y_pred)
    if P.shape[1] == 2:
        return float(np.mean((P[:, 1] - Y[:, 1]) ** 2))
    cumulative_p = np.cumsum(P, axis=1)[:, :-1]
    cumulative_y = np.cumsum(Y, axis=1)[:, :-1]
    return float(np.mean(np.sum((cumulative_p - cumulative_y) ** 2, axis=1) / (P.shape[1] - 1)))


def spherical_score(y_true: Any, y_pred: Any) -> float:
    _, P, idx = _proba(y_true, y_pred)
    norm = np.sqrt(np.sum(P**2, axis=1))
    return float(np.mean(safe_div(P[np.arange(idx.size), idx], norm)))


def zero_one_score(y_true: Any, y_pred: Any) -> float:
    _, P, idx = _proba(y_true, y_pred)
    return float(np.mean(np.argmax(P, axis=1) == idx))


def log_score(y_true: Any, y_pred: Any) -> float:
    return -log_loss(y_true, y_pred)


def class_wise_log_loss(y_true: Any, y_pred: Any, class_index: int = 0) -> float:
    yt, P, idx = _proba(y_true, y_pred)
    if class_index >= P.shape[1]:
        raise ValueError("class_index out of range")
    binary_y = (idx == class_index).astype(float)
    return float(
        -np.mean(
            binary_y * np.log(np.clip(P[:, class_index], EPS, 1.0))
            + (1 - binary_y) * np.log(np.clip(1.0 - P[:, class_index], EPS, 1.0))
        )
    )


def class_wise_brier(y_true: Any, y_pred: Any, class_index: int = 0) -> float:
    yt, P, idx = _proba(y_true, y_pred)
    if class_index >= P.shape[1]:
        raise ValueError("class_index out of range")
    binary_y = (idx == class_index).astype(float)
    return float(np.mean((P[:, class_index] - binary_y) ** 2))


def macro_log_loss(y_true: Any, y_pred: Any) -> float:
    _, P, _ = _proba(y_true, y_pred)
    return float(np.mean([class_wise_log_loss(y_true, y_pred, i) for i in range(P.shape[1])]))


def macro_brier(y_true: Any, y_pred: Any) -> float:
    _, P, _ = _proba(y_true, y_pred)
    return float(np.mean([class_wise_brier(y_true, y_pred, i) for i in range(P.shape[1])]))


# ---------------------------------------------------------------------------
# Calibration diagnostics
# ---------------------------------------------------------------------------
def calibration_slope(y_true: Any, y_pred: Any) -> float:
    y, p = _binary(y_true, y_pred)
    logit = np.log(p / (1.0 - p))
    X = np.column_stack([np.ones_like(logit), logit])
    beta = np.zeros(2)
    for _ in range(50):
        eta = np.clip(X @ beta, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1.0 - mu), 1e-9, None)
        hessian = X.T @ (w[:, None] * X) + 1e-9 * np.eye(2)
        gradient = X.T @ (y - mu)
        step = np.linalg.solve(hessian, gradient)
        beta += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return float(beta[1])


def calibration_intercept(y_true: Any, y_pred: Any) -> float:
    y, p = _binary(y_true, y_pred)
    logit = np.log(p / (1.0 - p))
    X = np.column_stack([np.ones_like(logit), logit])
    beta = np.zeros(2)
    for _ in range(50):
        eta = np.clip(X @ beta, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1.0 - mu), 1e-9, None)
        hessian = X.T @ (w[:, None] * X) + 1e-9 * np.eye(2)
        gradient = X.T @ (y - mu)
        step = np.linalg.solve(hessian, gradient)
        beta += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return float(beta[0])


def hosmer_lemeshow_statistic(y_true: Any, y_pred: Any, n_groups: int = 10) -> float:
    y, p = _binary(y_true, y_pred)
    order = np.argsort(p, kind="mergesort")
    groups = np.array_split(order, min(n_groups, y.size))
    statistic = 0.0
    for group in groups:
        if group.size == 0:
            continue
        observed = float(np.sum(y[group]))
        expected = float(np.sum(p[group]))
        denom = expected * (1.0 - expected / group.size)
        statistic += (observed - expected) ** 2 / max(denom, EPS)
    return float(statistic)


def spiegelhalter_z(y_true: Any, y_pred: Any) -> float:
    y, p = _binary(y_true, y_pred)
    denom = float(np.sqrt(np.sum(p * (1.0 - p))))
    return float(abs(np.sum(y) - np.sum(p)) / denom) if denom > 0 else 0.0


def ks_calibration(y_true: Any, y_pred: Any) -> float:
    y, p = _binary(y_true, y_pred)
    order = np.argsort(p, kind="mergesort")
    y = y[order]
    p = p[order]
    return float(np.max(np.abs(np.cumsum(y) / y.size - np.cumsum(p) / p.size)))


def calibration_in_the_large(y_true: Any, y_pred: Any) -> float:
    y, p = _binary(y_true, y_pred)
    return float(abs(np.mean(p) - np.mean(y)))


def discrimination_slope(y_true: Any, y_pred: Any) -> float:
    y, p = _binary(y_true, y_pred)
    if np.any(y == 1) and np.any(y == 0):
        return float(np.mean(p[y == 1]) - np.mean(p[y == 0]))
    return 0.0


def sharpness(y_true: Any, y_pred: Any) -> float:
    conf, _ = _confidence(y_true, y_pred)
    return float(np.mean(conf))


def sharpness_std(y_true: Any, y_pred: Any) -> float:
    conf, _ = _confidence(y_true, y_pred)
    return float(np.std(conf))


def mean_confidence(y_true: Any, y_pred: Any) -> float:
    return sharpness(y_true, y_pred)


def max_confidence(y_true: Any, y_pred: Any) -> float:
    conf, _ = _confidence(y_true, y_pred)
    k = max(1, int(round(conf.size * 0.1)))
    return float(np.mean(np.sort(conf)[-k:]))


def margin(y_true: Any, y_pred: Any) -> float:
    _, P, _ = _proba(y_true, y_pred)
    if P.shape[1] < 2:
        return 1.0
    top2 = -np.sort(-P, axis=1)[:, :2]
    return float(np.mean(top2[:, 0] - top2[:, 1]))


def predictive_entropy(y_true: Any, y_pred: Any) -> float:
    _, P, _ = _proba(y_true, y_pred)
    return float(np.mean(-np.sum(np.clip(P, EPS, 1.0) * np.log(np.clip(P, EPS, 1.0)), axis=1)))


def conditional_entropy(y_true: Any, y_pred: Any, n_bins: int = 10) -> float:
    conf, correct = _confidence(y_true, y_pred)
    total = conf.size
    value = 0.0
    for group in _bin_indices(conf, n_bins):
        if group.size == 0:
            continue
        rate = float(np.clip(np.mean(correct[group]), EPS, 1.0 - EPS))
        value += group.size / total * (-(rate * np.log(rate) + (1 - rate) * np.log(1 - rate)))
    return float(value)


def mutual_information_prediction(y_true: Any, y_pred: Any, n_bins: int = 10) -> float:
    return float(predictive_entropy(y_true, y_pred) - conditional_entropy(y_true, y_pred, n_bins))


def calibration_ratio(y_true: Any, y_pred: Any) -> float:
    y, p = _binary(y_true, y_pred)
    return float(safe_div(np.mean(p), np.mean(y)))


def resolution_skill_score(y_true: Any, y_pred: Any, n_bins: int = 10) -> float:
    uncertainty = brier_uncertainty(y_true, y_pred)
    return float(safe_div(brier_resolution(y_true, y_pred, n_bins), uncertainty))


def uncertainty_skill_score(y_true: Any, y_pred: Any, n_bins: int = 10) -> float:
    uncertainty = brier_uncertainty(y_true, y_pred)
    return float(1.0 - safe_div(brier_reliability(y_true, y_pred, n_bins), uncertainty))


# ---------------------------------------------------------------------------
# Distribution likelihoods
# ---------------------------------------------------------------------------
def _cols(y_pred: Any, count: int = 2) -> np.ndarray:
    P = np.asarray(y_pred, dtype=float)
    if P.ndim == 1:
        P = P[:, None]
    if P.shape[1] < count:
        raise ValueError(f"expected at least {count} parameter columns")
    return P


def _positive(values: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    return np.asarray(np.clip(values, eps, None), dtype=float)


def _nll_normal(y_true: Any, y_pred: Any) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    P = _cols(y_pred)
    mu, sigma = P[:, 0], _positive(np.abs(P[:, 1]))
    return float(np.mean(0.5 * np.log(2 * np.pi * sigma**2) + (y - mu) ** 2 / (2 * sigma**2)))


def _nll_laplace(y_true: Any, y_pred: Any) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    P = _cols(y_pred)
    mu, b = P[:, 0], _positive(np.abs(P[:, 1]))
    return float(np.mean(np.log(2 * b) + np.abs(y - mu) / b))


def _nll_cauchy(y_true: Any, y_pred: Any) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    P = _cols(y_pred)
    loc, scale = P[:, 0], _positive(np.abs(P[:, 1]))
    return float(np.mean(np.log(np.pi * scale) + np.log1p(((y - loc) / scale) ** 2)))


def _nll_student_t(y_true: Any, y_pred: Any, df: int = 5) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    P = _cols(y_pred)
    loc, scale = P[:, 0], _positive(np.abs(P[:, 1]))
    const = (
        math.lgamma((df + 1) / 2)
        - math.lgamma(df / 2)
        - 0.5 * math.log(df * math.pi)
        - np.log(scale)
    )
    return float(np.mean(-const + (df + 1) / 2 * np.log1p(((y - loc) / scale) ** 2 / df)))


def _nll_logistic(y_true: Any, y_pred: Any) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    P = _cols(y_pred)
    loc, scale = P[:, 0], _positive(np.abs(P[:, 1]))
    z = (y - loc) / scale
    return float(np.mean(np.log(scale) + z + 2 * np.log1p(np.exp(-z))))


def _nll_gumbel(y_true: Any, y_pred: Any) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    P = _cols(y_pred)
    loc, beta = P[:, 0], _positive(np.abs(P[:, 1]))
    z = (y - loc) / beta
    return float(np.mean(np.log(beta) + z + np.exp(-z)))


def _nll_exponential(y_true: Any, y_pred: Any) -> float:
    y = _positive(np.asarray(y_true, dtype=float).ravel())
    P = _cols(y_pred)
    scale = _positive(np.abs(P[:, 1]))
    return float(np.mean(np.log(scale) + y / scale))


def _nll_gamma(y_true: Any, y_pred: Any, shape: float = 2.0) -> float:
    y = _positive(np.asarray(y_true, dtype=float).ravel())
    P = _cols(y_pred)
    scale = _positive(np.abs(P[:, 1]))
    return float(
        np.mean(math.lgamma(shape) + shape * np.log(scale) + (1 - shape) * np.log(y) + y / scale)
    )


def _nll_weibull(y_true: Any, y_pred: Any) -> float:
    y = _positive(np.asarray(y_true, dtype=float).ravel())
    P = _cols(y_pred)
    shape, scale = _positive(np.abs(P[:, 0])), _positive(np.abs(P[:, 1]))
    return float(
        np.mean(
            -np.log(shape) + np.log(scale) - (shape - 1) * np.log(y / scale) + (y / scale) ** shape
        )
    )


def _nll_lognormal(y_true: Any, y_pred: Any) -> float:
    y = _positive(np.asarray(y_true, dtype=float).ravel())
    P = _cols(y_pred)
    mu, sigma = P[:, 0], _positive(np.abs(P[:, 1]))
    return float(
        np.mean(
            np.log(y)
            + np.log(sigma)
            + 0.5 * np.log(2 * np.pi)
            + (np.log(y) - mu) ** 2 / (2 * sigma**2)
        )
    )


def _nll_inverse_gaussian(y_true: Any, y_pred: Any) -> float:
    y = _positive(np.asarray(y_true, dtype=float).ravel())
    P = _cols(y_pred)
    mu, lam = _positive(np.abs(P[:, 0])), _positive(np.abs(P[:, 1]))
    # Wald density: f(y) = sqrt(lam / (2 pi y^3)) exp(-lam (y - mu)^2 / (2 mu^2 y)).
    # The log density subtracts that exponent and divides by lam under the
    # square root, so the negative log likelihood adds it and carries 3 log(y)
    # with a plus sign.  The earlier form added a term that was already part of
    # the exponent and flipped the sign of log(lam).
    return float(
        np.mean(
            0.5 * (math.log(2 * math.pi) + 3 * np.log(y) - np.log(lam))
            + lam * (y - mu) ** 2 / (2 * mu**2 * y)
        )
    )


def _nll_poisson(y_true: Any, y_pred: Any) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    P = _cols(y_pred, 1)
    mu = _positive(P[:, 0])
    return float(np.mean(mu - y * np.log(mu) + np.array([math.lgamma(v + 1) for v in y])))


def _nll_negative_binomial(y_true: Any, y_pred: Any) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    P = _cols(y_pred)
    mu, alpha = _positive(np.abs(P[:, 0])), _positive(np.abs(P[:, 1]))
    r = 1.0 / alpha
    p = r / (r + mu)
    # The bracket is the log *probability mass*, so the mean has to be negated:
    # a negative-binomial fit was scoring -6.7 (a likelihood) where the
    # contract is a positive negative log likelihood.
    return float(
        -np.mean(
            -np.array([math.lgamma(v + 1) for v in y])
            + np.array([math.lgamma(v + 1 / a) - math.lgamma(1 / a) for v, a in zip(y, alpha)])
            + r * np.log(1 - p)
            + y * np.log(p)
        )
    )


def _nll_beta(y_true: Any, y_pred: Any) -> float:
    y = np.clip(np.asarray(y_true, dtype=float).ravel(), 1e-9, 1 - 1e-9)
    P = _cols(y_pred)
    a, b = _positive(np.abs(P[:, 0])), _positive(np.abs(P[:, 1]))
    # Negative log *likelihood*: the beta log density already carries the
    # normalising lgamma term, so it is subtracted, not added.  Returning the
    # log density itself made a sharper fit score higher than a flat one.
    return float(
        -np.mean(
            np.array(
                [math.lgamma(ai + bi) - math.lgamma(ai) - math.lgamma(bi) for ai, bi in zip(a, b)]
            )
            + (a - 1) * np.log(y)
            + (b - 1) * np.log(1 - y)
        )
    )


def _nll_uniform(y_true: Any, y_pred: Any) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    P = _cols(y_pred)
    lower = np.minimum(P[:, 0], P[:, 1])
    upper = np.maximum(P[:, 0], P[:, 1])
    width = _positive(upper - lower)
    outside = np.maximum(0.0, np.maximum(lower - y, y - upper))
    return float(np.mean(np.log(width) + 100.0 * outside))


def _nll_chi_square(y_true: Any, y_pred: Any, df: float = 3.0) -> float:
    y = _positive(np.asarray(y_true, dtype=float).ravel())
    _ = _cols(y_pred, 1)
    return float(
        np.mean((1 - df / 2) * np.log(y) + y / 2 + (df / 2) * np.log(2) + math.lgamma(df / 2))
    )


# ---------------------------------------------------------------------------
# CRPS and interval scores
# ---------------------------------------------------------------------------
def _normal_cdf(x: np.ndarray) -> np.ndarray:
    return np.asarray(0.5 * (1.0 + np.vectorize(math.erf)(x / np.sqrt(2.0))), dtype=float)


def crps_normal(y_true: Any, y_pred: Any) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    P = _cols(y_pred)
    mu, sigma = P[:, 0], _positive(np.abs(P[:, 1]))
    z = (y - mu) / sigma
    phi = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return float(np.mean(sigma * (z * (2 * _normal_cdf(z) - 1) + 2 * phi - 1 / np.sqrt(np.pi))))


def crps_laplace(y_true: Any, y_pred: Any) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    P = _cols(y_pred)
    mu, b = P[:, 0], _positive(np.abs(P[:, 1]))
    error = np.abs(y - mu)
    return float(np.mean(error + b * np.exp(-error / b) - 0.75 * b))


def crps_normal_unit_scale(y_true: Any, y_pred: Any) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    P = _cols(y_pred)
    mu = P[:, 0]
    z = y - mu
    phi = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return float(np.mean(z * (2 * _normal_cdf(z) - 1) + 2 * phi - 1 / np.sqrt(np.pi)))


def crps_laplace_unit_scale(y_true: Any, y_pred: Any) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    P = _cols(y_pred)
    mu = P[:, 0]
    error = np.abs(y - mu)
    return float(np.mean(error + np.exp(-error) - 0.75))


def crps_empirical(y_true: Any, y_pred: Any) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    samples = np.asarray(y_pred, dtype=float)
    if samples.ndim != 2 or samples.shape[0] != y.size:
        raise ValueError("empirical CRPS expects (n_samples, n_draws)")
    first = np.mean(np.abs(samples - y[:, None]), axis=1)
    m = samples.shape[1]
    if m < 2:
        return float(np.mean(first))
    sorted_samples = np.sort(samples, axis=1)
    weights = 2 * np.arange(1, m + 1) - m - 1
    second = 2.0 * np.sum(sorted_samples * weights[None, :], axis=1) / (m * m)
    return float(np.mean(first - 0.5 * second))


def interval_score(y_true: Any, y_pred: Any, alpha: float = 0.1) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    P = np.asarray(y_pred, dtype=float)
    if P.ndim != 2 or P.shape[1] < 2:
        raise ValueError("interval metrics expect (n, 2) lower/upper bounds")
    lower = np.minimum(P[:, 0], P[:, 1])
    upper = np.maximum(P[:, 0], P[:, 1])
    score = (
        (upper - lower)
        + (2.0 / alpha) * np.maximum(0.0, lower - y)
        + (2.0 / alpha) * np.maximum(0.0, y - upper)
    )
    return float(np.mean(score))


def interval_coverage(y_true: Any, y_pred: Any) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    P = np.asarray(y_pred, dtype=float)
    lower = np.minimum(P[:, 0], P[:, 1])
    upper = np.maximum(P[:, 0], P[:, 1])
    return float(np.mean((y >= lower) & (y <= upper)))


def interval_width(y_true: Any, y_pred: Any) -> float:
    _ = np.asarray(y_true)
    P = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(P[:, 1] - P[:, 0])))


def temperature_nll(y_true: Any, y_pred: Any, temperature: float = 1.5) -> float:
    _, P, idx = _proba(y_true, y_pred)
    logits = np.log(np.clip(P, EPS, 1.0)) / max(temperature, EPS)
    logits = logits - np.max(logits, axis=1, keepdims=True)
    scaled = np.exp(logits)
    scaled = scaled / np.sum(scaled, axis=1, keepdims=True)
    picked = np.clip(scaled[np.arange(idx.size), idx], EPS, 1.0)
    return float(-np.mean(np.log(picked)))


# ---------------------------------------------------------------------------
# Catalog (100)
# ---------------------------------------------------------------------------
A = CAT.add

for _bins in (5, 10, 15, 20, 25):
    A(
        f"ece_{_bins}",
        f"expected calibration error with {_bins} bins",
        lambda a, b, n=_bins: _calibration(a, b, n, "width", 1.0),
        higher_is_better=False,
    )
    A(
        f"mce_{_bins}",
        f"maximum calibration error with {_bins} bins",
        lambda a, b, n=_bins: _calibration(a, b, n, "width", "max"),
        higher_is_better=False,
    )
    A(
        f"ace_{_bins}",
        f"adaptive calibration error with {_bins} bins",
        lambda a, b, n=_bins: _calibration(a, b, n, "frequency", 1.0),
        tier="variant",
        higher_is_better=False,
    )
    A(
        f"rms_calibration_error_{_bins}",
        f"RMS calibration error with {_bins} bins",
        lambda a, b, n=_bins: _calibration(a, b, n, "width", 2.0),
        higher_is_better=False,
    )

A("log_loss", "mean negative log likelihood of the true class", log_loss, higher_is_better=False)
for _smooth in (0.01, 0.05, 0.1, 0.2):
    A(
        f"log_loss_smoothed_{str(_smooth).replace('.', '_')}",
        f"log loss with label smoothing {_smooth}",
        lambda a, b, s=_smooth: log_loss_smoothed(a, b, s),
        higher_is_better=False,
    )
for _gamma in (0.5, 1.0, 2.0, 3.0, 5.0):
    A(
        f"focal_loss_gamma_{str(_gamma).replace('.', '_')}",
        f"focal loss with gamma={_gamma}",
        lambda a, b, g=_gamma: focal_loss(a, b, g),
        higher_is_better=False,
    )

A("brier_score", "mean squared probability error over classes", brier_score, higher_is_better=False)
A(
    "brier_binary",
    "mean squared probability error for the positive class",
    brier_binary,
    higher_is_better=False,
)
A("brier_macro", "class-averaged squared probability error", brier_macro, higher_is_better=False)
A(
    "brier_reliability",
    "reliability term of the Brier decomposition",
    brier_reliability,
    higher_is_better=False,
)
A("brier_resolution", "resolution term of the Brier decomposition", brier_resolution)
A("brier_uncertainty", "uncertainty term of the Brier decomposition", brier_uncertainty)
A("brier_skill_score", "1 - Brier / Brier of the base rate", brier_skill_score)
A(
    "ranked_probability_score",
    "ranked probability score",
    ranked_probability_score,
    higher_is_better=False,
)
A("spherical_score", "spherical scoring rule", spherical_score)
A("zero_one_score", "accuracy of the most likely class", zero_one_score)
A("log_score", "logarithmic score of the true class", log_score)

for _index in range(3):
    A(
        f"class_wise_log_loss_{_index}",
        f"one-vs-rest log loss for class {_index}",
        lambda a, b, i=_index: class_wise_log_loss(a, b, i),
        higher_is_better=False,
    )
    A(
        f"class_wise_brier_{_index}",
        f"one-vs-rest Brier score for class {_index}",
        lambda a, b, i=_index: class_wise_brier(a, b, i),
        higher_is_better=False,
    )

A("macro_log_loss", "class-averaged log loss", macro_log_loss, higher_is_better=False)

A("calibration_slope", "slope of y on logit(p), ideal 1", calibration_slope)
A("calibration_intercept", "intercept of y on logit(p), ideal 0", calibration_intercept)
A(
    "hosmer_lemeshow_statistic",
    "Hosmer-Lemeshow goodness-of-fit statistic",
    hosmer_lemeshow_statistic,
    higher_is_better=False,
)
A(
    "spiegelhalter_z",
    "absolute Spiegelhalter calibration z",
    spiegelhalter_z,
    higher_is_better=False,
)
A("ks_calibration", "maximum calibration-curve distance", ks_calibration, higher_is_better=False)
A(
    "calibration_in_the_large",
    "|mean(p) - mean(y)|",
    calibration_in_the_large,
    higher_is_better=False,
)
A("discrimination_slope", "mean(p | y=1) - mean(p | y=0)", discrimination_slope)
A("sharpness", "mean confidence of the forecast", sharpness)
A("sharpness_std", "standard deviation of confidence", sharpness_std)
A("mean_confidence", "mean maximum class probability", mean_confidence)
A("max_confidence", "mean confidence of the most confident decile", max_confidence)
A("margin", "mean gap between the top two probabilities", margin)
A("predictive_entropy", "mean entropy of the predicted distribution", predictive_entropy)
A("conditional_entropy", "entropy of outcomes given confidence bins", conditional_entropy)
A(
    "mutual_information_prediction",
    "predictive entropy minus conditional entropy",
    mutual_information_prediction,
)
A("calibration_ratio", "mean(p) / mean(y), ideal 1", calibration_ratio)
A("resolution_skill_score", "resolution / uncertainty", resolution_skill_score)
A("uncertainty_skill_score", "1 - reliability / uncertainty", uncertainty_skill_score)
for _bins in (10, 15, 20):
    A(
        f"adaptive_ece_{_bins}",
        f"adaptive calibration error with {_bins} frequency bins",
        lambda a, b, n=_bins: _calibration(a, b, n, "frequency", 1.0),
        tier="variant",
        higher_is_better=False,
    )

A(
    "nll_normal",
    "negative log likelihood, Normal",
    _nll_normal,
    kind="distribution_real",
    higher_is_better=False,
)
A(
    "nll_laplace",
    "negative log likelihood, Laplace",
    _nll_laplace,
    kind="distribution_real",
    higher_is_better=False,
)
A(
    "nll_cauchy",
    "negative log likelihood, Cauchy",
    _nll_cauchy,
    kind="distribution_real",
    higher_is_better=False,
)
A(
    "nll_student_t_3",
    "negative log likelihood, Student-t with df=3",
    lambda a, b: _nll_student_t(a, b, 3),
    kind="distribution_real",
    higher_is_better=False,
)
A(
    "nll_student_t_5",
    "negative log likelihood, Student-t with df=5",
    lambda a, b: _nll_student_t(a, b, 5),
    kind="distribution_real",
    higher_is_better=False,
)
A(
    "nll_student_t_10",
    "negative log likelihood, Student-t with df=10",
    lambda a, b: _nll_student_t(a, b, 10),
    kind="distribution_real",
    higher_is_better=False,
)
A(
    "nll_logistic",
    "negative log likelihood, Logistic",
    _nll_logistic,
    kind="distribution_real",
    higher_is_better=False,
)
A(
    "nll_gumbel",
    "negative log likelihood, Gumbel",
    _nll_gumbel,
    kind="distribution_real",
    higher_is_better=False,
)
A(
    "nll_exponential",
    "negative log likelihood, Exponential",
    _nll_exponential,
    kind="distribution_positive",
    higher_is_better=False,
)
A(
    "nll_gamma_1",
    "negative log likelihood, Gamma with shape=1",
    lambda a, b: _nll_gamma(a, b, 1),
    kind="distribution_positive",
    higher_is_better=False,
)
A(
    "nll_gamma_2",
    "negative log likelihood, Gamma with shape=2",
    lambda a, b: _nll_gamma(a, b, 2),
    kind="distribution_positive",
    higher_is_better=False,
)
A(
    "nll_gamma_5",
    "negative log likelihood, Gamma with shape=5",
    lambda a, b: _nll_gamma(a, b, 5),
    kind="distribution_positive",
    higher_is_better=False,
)
A(
    "nll_weibull",
    "negative log likelihood, Weibull",
    _nll_weibull,
    kind="distribution_positive",
    higher_is_better=False,
)
A(
    "nll_lognormal",
    "negative log likelihood, Log-Normal",
    _nll_lognormal,
    kind="distribution_positive",
    higher_is_better=False,
)
A(
    "nll_inverse_gaussian",
    "negative log likelihood, Inverse Gaussian",
    _nll_inverse_gaussian,
    kind="distribution_positive",
    higher_is_better=False,
)
A(
    "nll_chi_square_3",
    "negative log likelihood, Chi-square with df=3",
    lambda a, b: _nll_chi_square(a, b, 3),
    kind="distribution_positive",
    higher_is_better=False,
)
A(
    "nll_poisson",
    "negative log likelihood, Poisson",
    _nll_poisson,
    kind="distribution_count",
    higher_is_better=False,
)
A(
    "nll_negative_binomial",
    "negative log likelihood, Negative Binomial",
    _nll_negative_binomial,
    kind="distribution_count",
    higher_is_better=False,
)
A(
    "nll_beta",
    "negative log likelihood, Beta",
    _nll_beta,
    kind="distribution_unit",
    higher_is_better=False,
)
A(
    "nll_uniform",
    "negative log likelihood, Uniform",
    _nll_uniform,
    kind="intervals",
    higher_is_better=False,
)

A(
    "crps_normal",
    "CRPS for a Normal forecast",
    crps_normal,
    kind="distribution_real",
    higher_is_better=False,
)
A(
    "crps_laplace",
    "CRPS for a Laplace forecast",
    crps_laplace,
    kind="distribution_real",
    higher_is_better=False,
)
A(
    "crps_normal_unit_scale",
    "CRPS for a Normal forecast with unit scale",
    crps_normal_unit_scale,
    kind="distribution_real",
    higher_is_better=False,
)
A(
    "crps_laplace_unit_scale",
    "CRPS for a Laplace forecast with unit scale",
    crps_laplace_unit_scale,
    kind="distribution_real",
    higher_is_better=False,
)
A(
    "crps_empirical",
    "CRPS from forecast samples",
    crps_empirical,
    kind="samples",
    higher_is_better=False,
)

A(
    "temperature_nll_0_5",
    "log loss after temperature scaling T=0.5",
    lambda a, b: temperature_nll(a, b, 0.5),
    higher_is_better=False,
)
A(
    "temperature_nll_1_5",
    "log loss after temperature scaling T=1.5",
    lambda a, b: temperature_nll(a, b, 1.5),
    higher_is_better=False,
)
A(
    "temperature_nll_2",
    "log loss after temperature scaling T=2",
    lambda a, b: temperature_nll(a, b, 2.0),
    higher_is_better=False,
)

A(
    "interval_score_90",
    "interval score for a 90% prediction interval",
    lambda a, b: interval_score(a, b, 0.1),
    kind="intervals",
    higher_is_better=False,
)
A("coverage_90", "empirical coverage of a 90% interval", interval_coverage, kind="intervals")
A(
    "interval_width_90",
    "mean width of the 90% interval",
    interval_width,
    kind="intervals",
    higher_is_better=False,
)
