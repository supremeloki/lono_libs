"""Regression metrics: 100 error, fit and residual-diagnostic measures.

The catalog starts with the usual losses (MAE, MSE, RMSE, R-squared, MAPE) and
then covers percentage errors, scaled errors, robust losses (Huber, fair,
Cauchy, log-cosh), pinball quantiles, Tweedie deviances, normalised errors and
residual diagnostics such as skewness, kurtosis and Durbin-Watson.

All functions take two 1-D numeric arrays.  Forecast-scaled metrics accept an
optional ``y_train`` series; when it is omitted the in-sample differences of
``y_true`` are used as the naive benchmark.
"""

from __future__ import annotations

from statistics import NormalDist
from typing import Any, Optional, Tuple

import numpy as np

from .._utils import check_pair_float, safe_div
from ..registry import Category

CAT = Category("regression", kind="continuous")


def _pair(y_true: Any, y_pred: Any) -> Tuple[np.ndarray, np.ndarray]:
    yt, yp = check_pair_float(y_true, y_pred)
    return yt.ravel(), yp.ravel()


def _weights(y_true: Any, sample_weight: Any) -> np.ndarray:
    yt = np.asarray(y_true).ravel()
    if sample_weight is None:
        return np.ones(yt.size, dtype=float)
    w = np.asarray(sample_weight, dtype=float).ravel()
    if w.size != yt.size:
        raise ValueError("sample_weight must have one entry per sample")
    if np.any(w < 0):
        raise ValueError("sample_weight must be non-negative")
    return w


def _wmean(values: np.ndarray, w: np.ndarray) -> float:
    total = float(np.sum(w))
    return float(np.sum(values * w) / total) if total > 0 else float(np.mean(values))


# ---------------------------------------------------------------------------
# Core losses
# ---------------------------------------------------------------------------
def mae(y_true: Any, y_pred: Any, sample_weight: Any = None) -> float:
    yt, yp = _pair(y_true, y_pred)
    return _wmean(np.abs(yp - yt), _weights(yt, sample_weight))


def mse(y_true: Any, y_pred: Any, sample_weight: Any = None) -> float:
    yt, yp = _pair(y_true, y_pred)
    return _wmean((yp - yt) ** 2, _weights(yt, sample_weight))


def rmse(y_true: Any, y_pred: Any, sample_weight: Any = None) -> float:
    return float(np.sqrt(mse(y_true, y_pred, sample_weight)))


def median_absolute_error(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(np.median(np.abs(yp - yt)))


def max_error(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(np.max(np.abs(yp - yt)))


def _sse(yt: np.ndarray, yp: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * (yt - yp) ** 2))


def _sst(yt: np.ndarray, w: np.ndarray) -> float:
    mean = np.sum(w * yt) / np.sum(w)
    return float(np.sum(w * (yt - mean) ** 2))


def r2_score(y_true: Any, y_pred: Any, sample_weight: Any = None) -> float:
    yt, yp = _pair(y_true, y_pred)
    w = _weights(yt, sample_weight)
    total = _sst(yt, w)
    if total <= 0:
        return 1.0 if np.allclose(yt, yp) else 0.0
    return float(1.0 - _sse(yt, yp, w) / total)


def adjusted_r2(y_true: Any, y_pred: Any, n_features: int = 1) -> float:
    yt, yp = _pair(y_true, y_pred)
    n = yt.size
    r2 = r2_score(yt, yp)
    denom = n - n_features - 1
    if denom <= 0:
        return float(r2)
    return float(1.0 - (1.0 - r2) * (n - 1) / denom)


def r2_uncentered(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    denom = float(np.sum(yt * yt))
    if denom <= 0:
        return 0.0
    return float(1.0 - np.sum((yt - yp) ** 2) / denom)


def explained_variance_score(y_true: Any, y_pred: Any, sample_weight: Any = None) -> float:
    yt, yp = _pair(y_true, y_pred)
    w = _weights(yt, sample_weight)
    residual = yp - yt
    var_res = np.average((residual - np.average(residual, weights=w)) ** 2, weights=w)
    var_true = np.average((yt - np.average(yt, weights=w)) ** 2, weights=w)
    if var_true <= 0:
        return 1.0 if var_res <= 0 else 0.0
    return float(1.0 - var_res / var_true)


def mean_bias_error(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(np.mean(yp - yt))


def median_bias_error(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(np.median(yp - yt))


def mean_absolute_deviation(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(np.mean(np.abs(yt - np.mean(yt))))


def median_absolute_deviation(y_true: Any, y_pred: Any) -> float:
    yt, _ = _pair(y_true, y_pred)
    return float(np.median(np.abs(yt - np.median(yt))))


def residual_sum_of_squares(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(np.sum((yt - yp) ** 2))


def total_sum_of_squares(y_true: Any, y_pred: Any) -> float:
    yt, _ = _pair(y_true, y_pred)
    return float(np.sum((yt - np.mean(yt)) ** 2))


def residual_standard_error(y_true: Any, y_pred: Any, n_features: int = 1) -> float:
    yt, yp = _pair(y_true, y_pred)
    dof = yt.size - n_features - 1
    if dof <= 0:
        return float(np.sqrt(np.mean((yt - yp) ** 2)))
    return float(np.sqrt(np.sum((yt - yp) ** 2) / dof))


def variance_of_residuals(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(np.var(yp - yt))


def std_of_residuals(y_true: Any, y_pred: Any) -> float:
    return float(np.sqrt(variance_of_residuals(y_true, y_pred)))


# ---------------------------------------------------------------------------
# Percentage and relative errors
# ---------------------------------------------------------------------------
def _pct_denominator(yt: np.ndarray, epsilon: float) -> np.ndarray:
    return np.maximum(np.abs(yt), epsilon)


def mape(y_true: Any, y_pred: Any, epsilon: float = 1e-8) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(np.mean(np.abs(yp - yt) / _pct_denominator(yt, epsilon)))


def median_ape(y_true: Any, y_pred: Any, epsilon: float = 1e-8) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(np.median(np.abs(yp - yt) / _pct_denominator(yt, epsilon)))


def smape(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    denom = np.abs(yt) + np.abs(yp)
    return float(np.mean(safe_div(2.0 * np.abs(yp - yt), denom)))


def wape(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(safe_div(np.sum(np.abs(yp - yt)), np.sum(np.abs(yt))))


def mspe(y_true: Any, y_pred: Any, epsilon: float = 1e-8) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(np.mean(((yp - yt) / _pct_denominator(yt, epsilon)) ** 2))


def rmspe(y_true: Any, y_pred: Any, epsilon: float = 1e-8) -> float:
    return float(np.sqrt(mspe(y_true, y_pred, epsilon)))


def mean_relative_error(y_true: Any, y_pred: Any, epsilon: float = 1e-8) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(np.mean((yp - yt) / _pct_denominator(yt, epsilon)))


def median_relative_error(y_true: Any, y_pred: Any, epsilon: float = 1e-8) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(np.median((yp - yt) / _pct_denominator(yt, epsilon)))


def msle(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    if np.any(yt < -1) or np.any(yp < -1):
        raise ValueError("MSLE requires values greater than -1")
    return float(np.mean((np.log1p(yp) - np.log1p(yt)) ** 2))


def rmsle(y_true: Any, y_pred: Any) -> float:
    return float(np.sqrt(msle(y_true, y_pred)))


def mean_absolute_log_error(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    if np.any(yt <= 0) or np.any(yp <= 0):
        raise ValueError("log error requires positive values")
    return float(np.mean(np.abs(np.log(yp) - np.log(yt))))


def relative_absolute_error(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    denom = float(np.sum(np.abs(yt - np.mean(yt))))
    return float(safe_div(np.sum(np.abs(yp - yt)), denom))


def relative_squared_error(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(safe_div(np.sum((yp - yt) ** 2), _sst(yt, np.ones_like(yt))))


def _naive_scale(y_true: np.ndarray, y_train: Optional[Any], period: int) -> float:
    if y_train is not None and np.asarray(y_train).size > 0:
        base = np.asarray(y_train, dtype=float).ravel()
    else:
        base = y_true
    diffs = np.abs(base[period:] - base[:-period])
    return float(np.mean(diffs)) if diffs.size else 0.0


def mase(
    y_true: Any,
    y_pred: Any,
    y_train: Any = None,
    period: int = 1,
) -> float:
    yt, yp = _pair(y_true, y_pred)
    scale = _naive_scale(yt, y_train, period)
    return float(safe_div(np.mean(np.abs(yt - yp)), scale))


def rmsse(
    y_true: Any,
    y_pred: Any,
    y_train: Any = None,
    period: int = 1,
) -> float:
    yt, yp = _pair(y_true, y_pred)
    if y_train is not None and np.asarray(y_train).size > 0:
        base = np.asarray(y_train, dtype=float).ravel()
    else:
        base = yt
    diffs = base[period:] - base[:-period]
    scale = float(np.sqrt(np.mean(diffs**2))) if diffs.size else 0.0
    return float(safe_div(np.sqrt(np.mean((yt - yp) ** 2)), scale))


def mean_absolute_error_relative_to_mean(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(safe_div(np.mean(np.abs(yt - yp)), np.mean(np.abs(yt))))


def median_absolute_error_relative_to_median(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(safe_div(np.median(np.abs(yt - yp)), np.median(np.abs(yt))))


def mean_squared_error_relative_to_variance(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(safe_div(np.mean((yt - yp) ** 2), np.var(yt)))


def explained_variance_ratio(y_true: Any, y_pred: Any) -> float:
    return explained_variance_score(y_true, y_pred)


def normalized_rmse_range(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    span = float(np.max(yt) - np.min(yt))
    return float(safe_div(np.sqrt(np.mean((yt - yp) ** 2)), span))


def normalized_rmse_std(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(safe_div(np.sqrt(np.mean((yt - yp) ** 2)), np.std(yt)))


def normalized_mae_mean(y_true: Any, y_pred: Any) -> float:
    return mean_absolute_error_relative_to_mean(y_true, y_pred)


def mae_over_iqr(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(safe_div(np.mean(np.abs(yt - yp)), np.subtract(*np.percentile(yt, [75, 25]))))


def median_ae_over_iqr(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(safe_div(np.median(np.abs(yt - yp)), np.subtract(*np.percentile(yt, [75, 25]))))


def rmse_over_iqr(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(
        safe_div(np.sqrt(np.mean((yt - yp) ** 2)), np.subtract(*np.percentile(yt, [75, 25])))
    )


def mae_over_range(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    span = float(np.ptp(yt))
    return float(safe_div(np.mean(np.abs(yt - yp)), span))


def coefficient_of_variation_rmse(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(safe_div(np.sqrt(np.mean((yt - yp) ** 2)), np.mean(yt)))


def _magnitude_weights(y_true: Any) -> np.ndarray:
    return np.abs(np.asarray(y_true, dtype=float).ravel()) + 1e-12


def mae_weighted_by_actual(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    w = _magnitude_weights(yt)
    return _wmean(np.abs(yt - yp), w)


def mse_weighted_by_actual(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return _wmean((yt - yp) ** 2, _magnitude_weights(yt))


def rmse_weighted_by_actual(y_true: Any, y_pred: Any) -> float:
    return float(np.sqrt(mse_weighted_by_actual(y_true, y_pred)))


def mape_weighted_by_actual(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    w = _magnitude_weights(yt)
    return _wmean(np.abs(yt - yp) / np.maximum(np.abs(yt), 1e-8), w)


def r2_weighted_by_actual(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    w = _magnitude_weights(yt)
    total = _sst(yt, w)
    if total <= 0:
        return 1.0 if np.allclose(yt, yp) else 0.0
    return float(1.0 - _sse(yt, yp, w) / total)


# ---------------------------------------------------------------------------
# Robust losses
# ---------------------------------------------------------------------------
def huber_loss(y_true: Any, y_pred: Any, delta: float = 1.0) -> float:
    yt, yp = _pair(y_true, y_pred)
    error = np.abs(yt - yp)
    quadratic = np.minimum(error, delta)
    linear = error - quadratic
    return float(np.mean(0.5 * quadratic**2 + delta * linear))


def pseudo_huber_loss(y_true: Any, y_pred: Any, delta: float = 1.0) -> float:
    yt, yp = _pair(y_true, y_pred)
    error = yt - yp
    return float(np.mean(delta**2 * (np.sqrt(1.0 + (error / delta) ** 2) - 1.0)))


def log_cosh_loss(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    error = yt - yp
    return float(np.mean(np.logaddexp(error, -error) - np.log(2.0)))


def fair_loss(y_true: Any, y_pred: Any, c: float = 1.0) -> float:
    yt, yp = _pair(y_true, y_pred)
    error = np.abs(yt - yp)
    return float(np.mean(c * error - c**2 * np.log1p(error / c)))


def cauchy_loss(y_true: Any, y_pred: Any, c: float = 1.0) -> float:
    yt, yp = _pair(y_true, y_pred)
    error = yt - yp
    return float(np.mean(0.5 * c**2 * np.log1p((error / c) ** 2)))


def arctan_loss(y_true: Any, y_pred: Any, c: float = 1.0) -> float:
    yt, yp = _pair(y_true, y_pred)
    error = yt - yp
    return float(np.mean(np.arctan(error / c) ** 2))


def smooth_l1_loss(y_true: Any, y_pred: Any, beta: float = 1.0) -> float:
    return huber_loss(y_true, y_pred, delta=beta)


def epsilon_insensitive(y_true: Any, y_pred: Any, epsilon: float = 0.1) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(np.mean(np.maximum(0.0, np.abs(yt - yp) - epsilon)))


def squared_epsilon_insensitive(y_true: Any, y_pred: Any, epsilon: float = 0.1) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(np.mean(np.maximum(0.0, np.abs(yt - yp) - epsilon) ** 2))


def pinball_loss(y_true: Any, y_pred: Any, quantile: float = 0.5) -> float:
    yt, yp = _pair(y_true, y_pred)
    error = yt - yp
    return float(np.mean(np.maximum(quantile * error, (quantile - 1.0) * error)))


def mean_lp_loss(y_true: Any, y_pred: Any, p: float = 3.0) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp) ** p) ** (1.0 / p))


def tweedie_deviance(y_true: Any, y_pred: Any, power: float = 1.5) -> float:
    yt, yp = _pair(y_true, y_pred)
    if np.any(yp <= 0) or np.any(yt < 0):
        raise ValueError("Tweedie deviance requires y_pred > 0 and y_true >= 0")
    if power == 0:
        return float(np.mean((yt - yp) ** 2))
    if power == 1:
        mask = yt > 0
        if not np.any(mask):
            return 0.0
        return float(2.0 * np.mean(yt[mask] * np.log(yt[mask] / yp[mask]) - (yt[mask] - yp[mask])))
    if power == 2:
        return float(np.mean((yt - yp) ** 2 / yp**2))
    term = (
        yt ** (2 - power) / ((1 - power) * (2 - power))
        - yt * yp ** (1 - power) / (1 - power)
        + yp ** (2 - power) / (2 - power)
    )
    return float(2.0 * np.mean(term))


def poisson_deviance(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    mask = yt > 0
    value = 2.0 * (yt[mask] * np.log(yt[mask] / yp[mask]) - (yt[mask] - yp[mask]))
    return float(np.mean(value))


def gamma_deviance(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return float(2.0 * np.mean(np.log(yp / yt) + yt / yp - 1.0))


# ---------------------------------------------------------------------------
# Residual diagnostics
# ---------------------------------------------------------------------------
def _residuals(y_true: Any, y_pred: Any) -> np.ndarray:
    yt, yp = _pair(y_true, y_pred)
    return np.asarray(yp - yt, dtype=float)


def skewness_residuals(y_true: Any, y_pred: Any) -> float:
    values = _residuals(y_true, y_pred)
    n = values.size
    if n < 3:
        return 0.0
    centered = values - values.mean()
    m2 = np.mean(centered**2)
    if m2 <= 0:
        return 0.0
    g1 = np.mean(centered**3) / m2**1.5
    return float(g1 * np.sqrt(n * (n - 1)) / (n - 2))


def kurtosis_residuals(y_true: Any, y_pred: Any) -> float:
    values = _residuals(y_true, y_pred)
    n = values.size
    centered = values - values.mean()
    m2 = np.mean(centered**2)
    if m2 <= 0 or n < 4:
        return 0.0
    g2 = np.mean(centered**4) / m2**2 - 3.0
    return float(((n - 1) / ((n - 2) * (n - 3))) * ((n + 1) * g2 + 6.0))


def excess_kurtosis_residuals(y_true: Any, y_pred: Any) -> float:
    values = _residuals(y_true, y_pred)
    centered = values - values.mean()
    m2 = np.mean(centered**2)
    return float(np.mean(centered**4) / m2**2 - 3.0) if m2 > 0 else 0.0


def jarque_bera_statistic(y_true: Any, y_pred: Any) -> float:
    values = _residuals(y_true, y_pred)
    n = values.size
    centered = values - values.mean()
    m2 = np.mean(centered**2)
    if m2 <= 0:
        return 0.0
    # The test statistic is defined on the method-of-moments skewness and
    # excess kurtosis.  It used to take the bias-corrected skewness from
    # `skewness_residuals` and the uncorrected kurtosis, which mixes two
    # conventions and put the statistic 0.14% away from scipy's.
    s = float(np.mean(centered**3) / m2**1.5)
    k = float(np.mean(centered**4) / m2**2 - 3.0)
    return float(n / 6.0 * (s**2 + k**2 / 4.0))


def shapiro_francia_statistic(y_true: Any, y_pred: Any) -> float:
    values = np.sort(_residuals(y_true, y_pred))
    n = values.size
    if n < 3:
        return 0.0
    normal = NormalDist()
    positions = [(i - 0.375) / (n + 0.25) for i in range(1, n + 1)]
    expected = np.array([normal.inv_cdf(p) for p in positions])
    denominator = float(np.sum((values - values.mean()) ** 2))
    if denominator <= 0:
        return 1.0
    return float(np.sum(expected * values) ** 2 / (denominator * np.sum(expected**2)))


def durbin_watson(y_true: Any, y_pred: Any) -> float:
    errors = _residuals(y_true, y_pred)
    denom = float(np.sum(errors**2))
    if denom <= 0:
        return 0.0
    return float(np.sum(np.diff(errors) ** 2) / denom)


def residual_autocorrelation(y_true: Any, y_pred: Any, lag: int = 1) -> float:
    errors = _residuals(y_true, y_pred)
    if lag <= 0 or lag >= errors.size:
        return 0.0
    a = errors[:-lag] - errors[:-lag].mean()
    b = errors[lag:] - errors[lag:].mean()
    denom = float(np.sqrt(np.sum(a**2) * np.sum(b**2)))
    return float(np.sum(a * b) / denom) if denom > 0 else 0.0


def r2_log(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return r2_score(np.log1p(yt), np.log1p(yp))


def r2_sqrt(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    return r2_score(np.sqrt(np.abs(yt)), np.sqrt(np.abs(yp)))


def r2_ranks(y_true: Any, y_pred: Any) -> float:
    from .._utils import pearson, rankdata

    yt, yp = _pair(y_true, y_pred)
    return float(pearson(rankdata(yt), rankdata(yp)) ** 2)


def concordance_correlation_coefficient(y_true: Any, y_pred: Any) -> float:
    yt, yp = _pair(y_true, y_pred)
    mean_t, mean_p = float(np.mean(yt)), float(np.mean(yp))
    var_t, var_p = float(np.var(yt)), float(np.var(yp))
    covariance = float(np.mean((yt - mean_t) * (yp - mean_p)))
    denom = var_t + var_p + (mean_t - mean_p) ** 2
    return float(2.0 * covariance / denom) if denom > 0 else 0.0


# ---------------------------------------------------------------------------
# Catalog (100)
# ---------------------------------------------------------------------------
R = CAT.add

R("mae", "mean |y - yhat|", mae, higher_is_better=False, tags=("basic",))
R("mse", "mean (y - yhat)^2", mse, higher_is_better=False, tags=("basic",))
R("rmse", "sqrt of MSE", rmse, higher_is_better=False)
R("r2_score", "1 - SSE / SST", r2_score)
R("adjusted_r2", "R2 adjusted for the number of features", adjusted_r2)
R("r2_uncentered", "1 - SSE / sum(y^2)", r2_uncentered)
R("explained_variance_score", "1 - Var(residual) / Var(y)", explained_variance_score)
R("median_absolute_error", "median |y - yhat|", median_absolute_error, higher_is_better=False)
R("max_error", "largest absolute residual", max_error, higher_is_better=False)
R("mean_bias_error", "mean(yhat - y)", mean_bias_error, higher_is_better=False, tags=("bias",))
R("median_bias_error", "median(yhat - y)", median_bias_error, higher_is_better=False)
R("mape", "mean |y - yhat| / |y|", mape, higher_is_better=False)
R("median_ape", "median |y - yhat| / |y|", median_ape, higher_is_better=False)
R("smape", "mean 2|y - yhat| / (|y| + |yhat|)", smape, higher_is_better=False)
R("wape", "sum |y - yhat| / sum |y|", wape, higher_is_better=False)
R("mspe", "mean squared percentage error", mspe, higher_is_better=False)
R("rmspe", "root mean squared percentage error", rmspe, higher_is_better=False)
R("mean_relative_error", "mean (yhat - y) / y", mean_relative_error, higher_is_better=False)
R("median_relative_error", "median (yhat - y) / y", median_relative_error, higher_is_better=False)
R("msle", "mean squared log error", msle, higher_is_better=False)
R("rmsle", "root mean squared log error", rmsle, higher_is_better=False)
R(
    "mean_absolute_log_error",
    "mean |log(yhat) - log(y)|",
    mean_absolute_log_error,
    higher_is_better=False,
)
R(
    "relative_absolute_error",
    "SAE / sum |y - mean(y)|",
    relative_absolute_error,
    higher_is_better=False,
)
R("relative_squared_error", "SSE / SST", relative_squared_error, higher_is_better=False)
R("mase", "MAE / naive scale", mase, higher_is_better=False)
R("rmsse", "RMSE / naive RMS scale", rmsse, higher_is_better=False)
R(
    "mean_absolute_error_relative_to_mean",
    "MAE / mean |y|",
    mean_absolute_error_relative_to_mean,
    higher_is_better=False,
)
R(
    "median_absolute_error_relative_to_median",
    "MdAE / median |y|",
    median_absolute_error_relative_to_median,
    higher_is_better=False,
)
R(
    "mean_squared_error_relative_to_variance",
    "MSE / Var(y)",
    mean_squared_error_relative_to_variance,
    higher_is_better=False,
)
R(
    "residual_sum_of_squares",
    "sum of squared residuals",
    residual_sum_of_squares,
    higher_is_better=False,
)
R("total_sum_of_squares", "sum of squared deviations from the mean", total_sum_of_squares)
R(
    "residual_standard_error",
    "sqrt(SSE / (n - p - 1))",
    residual_standard_error,
    higher_is_better=False,
)
R("mean_absolute_deviation", "mean |y - mean(y)|", mean_absolute_deviation)
R("median_absolute_deviation", "median |y - median(y)|", median_absolute_deviation)
R("variance_of_residuals", "variance of yhat - y", variance_of_residuals, higher_is_better=False)
R("std_of_residuals", "standard deviation of yhat - y", std_of_residuals, higher_is_better=False)
R(
    "coefficient_of_variation_rmse",
    "RMSE / mean(y)",
    coefficient_of_variation_rmse,
    higher_is_better=False,
)
R("normalized_rmse_range", "RMSE / range(y)", normalized_rmse_range, higher_is_better=False)
R("normalized_rmse_std", "RMSE / std(y)", normalized_rmse_std, higher_is_better=False)
R("normalized_mae_mean", "MAE / mean |y|", normalized_mae_mean, higher_is_better=False)
R("mae_over_iqr", "MAE / IQR(y)", mae_over_iqr, higher_is_better=False)
R("median_ae_over_iqr", "MdAE / IQR(y)", median_ae_over_iqr, higher_is_better=False)
R("rmse_over_iqr", "RMSE / IQR(y)", rmse_over_iqr, higher_is_better=False)
R("mae_over_range", "MAE / range(y)", mae_over_range, higher_is_better=False)
R("mae_weighted_by_actual", "|y|-weighted MAE", mae_weighted_by_actual, higher_is_better=False)
R("mse_weighted_by_actual", "|y|-weighted MSE", mse_weighted_by_actual, higher_is_better=False)
R("rmse_weighted_by_actual", "|y|-weighted RMSE", rmse_weighted_by_actual, higher_is_better=False)
R("mape_weighted_by_actual", "|y|-weighted MAPE", mape_weighted_by_actual, higher_is_better=False)
R("r2_weighted_by_actual", "|y|-weighted R2", r2_weighted_by_actual)
R("huber_loss", "Huber loss, delta = 1", huber_loss, higher_is_better=False)
R("pseudo_huber_loss", "pseudo-Huber loss, delta = 1", pseudo_huber_loss, higher_is_better=False)
R("log_cosh_loss", "log(cosh(y - yhat))", log_cosh_loss, higher_is_better=False)
R("fair_loss", "fair loss, c = 1", fair_loss, higher_is_better=False)
R("cauchy_loss", "Cauchy loss, c = 1", cauchy_loss, higher_is_better=False)
R("arctan_loss", "arctan loss, c = 1", arctan_loss, higher_is_better=False)
R("smooth_l1_loss", "smooth L1 loss, beta = 1", smooth_l1_loss, higher_is_better=False)
R(
    "epsilon_insensitive",
    "epsilon-insensitive loss, eps = 0.1",
    epsilon_insensitive,
    higher_is_better=False,
)
R(
    "squared_epsilon_insensitive",
    "squared epsilon-insensitive loss",
    squared_epsilon_insensitive,
    higher_is_better=False,
)
R("tweedie_deviance", "Tweedie deviance, power = 1.5", tweedie_deviance, higher_is_better=False)
R("poisson_deviance", "Poisson deviance", poisson_deviance, higher_is_better=False)
R("gamma_deviance", "Gamma deviance", gamma_deviance, higher_is_better=False)

for _q in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95):
    R(
        f"pinball_loss_q{str(_q).replace('.', '_')}",
        f"pinball loss at quantile {_q}",
        lambda yt, yp, _q=_q: pinball_loss(yt, yp, quantile=_q),
        higher_is_better=False,
    )

for _p in (1.5, 3.0, 4.0, 5.0, 6.0, 8.0):
    R(
        f"mean_lp_loss_p{str(_p).replace('.', '_')}",
        f"L{_p} norm of the residuals: (mean |y - yhat|^p)^(1/p)",
        lambda yt, yp, _p=_p: mean_lp_loss(yt, yp, p=_p),
        higher_is_better=False,
    )

for _delta in (0.25, 0.5, 2.0, 5.0, 10.0):
    R(
        f"huber_loss_delta_{str(_delta).replace('.', '_')}",
        f"Huber loss with delta={_delta}",
        lambda yt, yp, _d=_delta: huber_loss(yt, yp, delta=_d),
        higher_is_better=False,
    )

for _eps in (0.01, 0.05, 0.2, 0.5):
    R(
        f"epsilon_insensitive_{str(_eps).replace('.', '_')}",
        f"epsilon-insensitive loss with epsilon={_eps}",
        lambda yt, yp, _e=_eps: epsilon_insensitive(yt, yp, epsilon=_e),
        higher_is_better=False,
    )

for _power in (0.0, 0.5, 1.0, 2.5, 3.0):
    R(
        f"tweedie_deviance_p{str(_power).replace('.', '_')}",
        f"Tweedie deviance with power={_power}",
        lambda yt, yp, _p=_power: tweedie_deviance(yt, yp, power=_p),
        higher_is_better=False,
    )

R(
    "skewness_residuals",
    "adjusted Fisher-Pearson skewness of residuals",
    skewness_residuals,
    higher_is_better=False,
)
R("kurtosis_residuals", "excess kurtosis of residuals", kurtosis_residuals, higher_is_better=False)
R(
    "excess_kurtosis_residuals",
    "raw excess kurtosis of residuals",
    excess_kurtosis_residuals,
    higher_is_better=False,
)
R(
    "jarque_bera_statistic",
    "Jarque-Bera normality statistic",
    jarque_bera_statistic,
    higher_is_better=False,
)
R("shapiro_francia_statistic", "Shapiro-Francia normality statistic", shapiro_francia_statistic)
R("durbin_watson", "Durbin-Watson autocorrelation statistic", durbin_watson)
R(
    "residual_autocorrelation_lag1",
    "residual autocorrelation at lag 1",
    lambda a, b: residual_autocorrelation(a, b, 1),
    higher_is_better=False,
)
R(
    "residual_autocorrelation_lag2",
    "residual autocorrelation at lag 2",
    lambda a, b: residual_autocorrelation(a, b, 2),
    higher_is_better=False,
)
R("r2_log", "R2 computed on log1p values", r2_log)
R("r2_sqrt", "R2 computed on square roots", r2_sqrt)
R("r2_ranks", "squared Spearman correlation", r2_ranks)
R(
    "concordance_correlation_coefficient",
    "Lin's concordance correlation",
    concordance_correlation_coefficient,
)
