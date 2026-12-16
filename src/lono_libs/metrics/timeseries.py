"""Time-series metrics: 100 accuracy, skill, residual and structure measures.

The family answers four questions about a forecast:

* **Accuracy** - MAE/RMSE/MAPE, MASE/RMSSE, scaled and relative errors.
* **Skill** - naive-forecast skill scores, Theil U1/U2, directional and
  turning-point accuracy, tracking signal.
* **Uncertainty** - pinball and quantile losses, interval coverage, CRPS,
  Winkler score and calibration.
* **Structure** - residuals, autocorrelation, Ljung-Box, runs test, spectral
  flatness, Hurst exponent, trend and seasonality strength, DTW.

All functions take two equally long series; the last argument conventions match
the rest of the catalog (``y_true`` first, forecast second).
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any, Tuple

import numpy as np

from .._utils import check_pair_float, safe_div
from .._utils import entropy as _entropy
from ..registry import Category

CAT = Category("timeseries", kind="series", higher_is_better=True)
EPS = 1e-12


def _series(y_true: Any, y_pred: Any) -> Tuple[np.ndarray, np.ndarray]:
    a, b = check_pair_float(y_true, y_pred)
    return a.ravel(), b.ravel()


def _errors(y_true: Any, y_pred: Any) -> np.ndarray:
    a, b = _series(y_true, y_pred)
    return np.asarray(b - a, dtype=float)


def _naive_scale(a: np.ndarray, period: int = 1) -> float:
    if a.size <= period:
        return 0.0
    return float(np.mean(np.abs(np.diff(a, n=period))))


def _acf(values: np.ndarray, lag: int) -> float:
    if lag <= 0 or lag >= values.size:
        return 0.0
    a = values[:-lag] - values[:-lag].mean()
    b = values[lag:] - values[lag:].mean()
    denom = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return float(safe_div(np.sum(a * b), denom))


def _runs(values: np.ndarray) -> int:
    if values.size < 2:
        return 1
    runs = 1
    for i in range(1, values.size):
        if values[i] != values[i - 1]:
            runs += 1
    return runs


def _spectrum(values: np.ndarray) -> np.ndarray:
    if values.size < 2:
        return np.array([1.0])
    return np.abs(np.fft.rfft(values - values.mean())) ** 2


def _crps_normal(actual: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    sigma = np.maximum(np.abs(sigma), EPS)
    z = (actual - mu) / sigma
    cdf = np.array([0.5 * (1.0 + math.erf(value / math.sqrt(2.0))) for value in z])
    pdf = np.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)
    return float(np.mean(sigma * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / math.sqrt(np.pi))))


# ---------------------------------------------------------------------------
# Accuracy
# ---------------------------------------------------------------------------
def ts_mae(y_true: Any, y_pred: Any) -> float:
    return float(np.mean(np.abs(_errors(y_true, y_pred))))


def ts_mse(y_true: Any, y_pred: Any) -> float:
    return float(np.mean(_errors(y_true, y_pred) ** 2))


def ts_rmse(y_true: Any, y_pred: Any) -> float:
    return float(np.sqrt(ts_mse(y_true, y_pred)))


def ts_mape(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(np.mean(np.abs(b - a) / np.maximum(np.abs(a), EPS)))


def ts_smape(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(np.mean(2.0 * np.abs(b - a) / np.maximum(np.abs(a) + np.abs(b), EPS)))


def ts_mase(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(safe_div(np.mean(np.abs(b - a)), _naive_scale(a)))


def ts_rmsse(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    if a.size < 2:
        return 0.0
    scale = float(np.sqrt(np.mean(np.diff(a) ** 2)))
    return float(safe_div(np.sqrt(np.mean((b - a) ** 2)), scale))


def ts_mase_period2(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    if a.size < 3:
        return 0.0
    scale = float(np.mean(np.abs(a[2:] - a[:-2])))
    return float(safe_div(np.mean(np.abs(b - a)), scale))


def ts_mape_symmetric(y_true: Any, y_pred: Any) -> float:
    return ts_smape(y_true, y_pred)


def ts_wape(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(safe_div(np.sum(np.abs(b - a)), np.sum(np.abs(a))))


def ts_msle(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(np.mean((np.log1p(np.maximum(b, 0)) - np.log1p(np.maximum(a, 0))) ** 2))


def ts_rmsle(y_true: Any, y_pred: Any) -> float:
    return float(np.sqrt(ts_msle(y_true, y_pred)))


def ts_rae(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(safe_div(np.sum(np.abs(b - a)), np.sum(np.abs(a - a.mean()))))


def ts_rse(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(safe_div(np.sum((b - a) ** 2), np.sum((a - a.mean()) ** 2)))


def ts_nmae(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(safe_div(np.mean(np.abs(b - a)), np.mean(np.abs(a))))


def ts_nrmse_range(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(safe_div(np.sqrt(np.mean((b - a) ** 2)), np.ptp(a)))


def ts_nrmse_std(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(safe_div(np.sqrt(np.mean((b - a) ** 2)), np.std(a)))


def ts_nrmse_iqr(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(safe_div(np.sqrt(np.mean((b - a) ** 2)), np.subtract(*np.percentile(a, [75, 25]))))


def ts_mae_relative(y_true: Any, y_pred: Any) -> float:
    return ts_nmae(y_true, y_pred)


def ts_bias(y_true: Any, y_pred: Any) -> float:
    return float(np.mean(_errors(y_true, y_pred)))


def ts_median_bias(y_true: Any, y_pred: Any) -> float:
    return float(np.median(_errors(y_true, y_pred)))


def ts_relative_bias(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(safe_div(np.sum(b - a), np.sum(a)))


# ---------------------------------------------------------------------------
# Skill and direction
# ---------------------------------------------------------------------------
def ts_pocid(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    if a.size < 3:
        return 0.0
    actual_change = np.sign(np.diff(a))
    forecast_change = np.sign(b[1:] - a[:-1])
    return float(np.mean(actual_change == forecast_change))


def ts_directional_accuracy(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    if a.size < 2:
        return 0.0
    return float(np.mean(np.sign(np.diff(a)) == np.sign(np.diff(b))))


def ts_directional_accuracy_weighted(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    if a.size < 2:
        return 0.0
    changes = np.abs(np.diff(a))
    correct = (np.sign(np.diff(a)) == np.sign(np.diff(b))).astype(float)
    return float(safe_div(np.sum(correct * changes), np.sum(changes)))


def ts_hit_rate(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    threshold = np.median(np.abs(a))
    return float(np.mean((np.abs(b - a) <= threshold)))


def ts_theil_u1(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    denom = math.sqrt(np.mean(a**2)) + math.sqrt(np.mean(b**2))
    return float(safe_div(math.sqrt(np.mean((b - a) ** 2)), denom))


def ts_theil_u2(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    if a.size < 2:
        return 0.0
    naive = np.diff(a)
    scale = math.sqrt(np.mean(naive**2))
    return float(safe_div(math.sqrt(np.mean((b[1:] - a[1:]) ** 2)), scale))


def ts_theil_u2_naive(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    if a.size < 2:
        return 0.0
    naive = a[:-1]
    return float(
        safe_div(math.sqrt(np.mean((b[1:] - a[1:]) ** 2)), math.sqrt(np.mean((naive - a[1:]) ** 2)))
    )


def ts_naive_forecast_mae(y_true: Any, y_pred: Any) -> float:
    a, _ = _series(y_true, y_pred)
    return float(np.mean(np.abs(np.diff(a)))) if a.size > 1 else 0.0


def ts_naive_forecast_rmse(y_true: Any, y_pred: Any) -> float:
    a, _ = _series(y_true, y_pred)
    return float(np.sqrt(np.mean(np.diff(a) ** 2))) if a.size > 1 else 0.0


def ts_skill_score_mae(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    naive = float(np.mean(np.abs(np.diff(a)))) if a.size > 1 else 0.0
    return float(1.0 - safe_div(np.mean(np.abs(b - a)), naive))


def ts_skill_score_mse(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    naive = float(np.mean(np.diff(a) ** 2)) if a.size > 1 else 0.0
    return float(1.0 - safe_div(np.mean((b - a) ** 2), naive))


def ts_forecast_bias_ratio(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(safe_div(np.sum(b), np.sum(a)))


def ts_tracking_signal(y_true: Any, y_pred: Any) -> float:
    errors = _errors(y_true, y_pred)
    mad = float(np.mean(np.abs(errors)))
    return float(safe_div(np.sum(errors), mad))


def ts_tracking_signal_smoothed(y_true: Any, y_pred: Any) -> float:
    errors = _errors(y_true, y_pred)
    if errors.size < 2:
        return 0.0
    smoothed = np.convolve(errors, np.ones(3) / 3.0, mode="valid")
    return float(safe_div(np.sum(smoothed), np.mean(np.abs(smoothed))))


def ts_no_change_accuracy(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    if a.size < 2:
        return 1.0
    no_change = np.abs(np.diff(a)) <= EPS
    predicted = np.abs(b[1:] - a[:-1]) <= EPS
    return float(np.mean(no_change == predicted))


def ts_turning_point_accuracy(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    if a.size < 3:
        return 0.0
    da = np.diff(np.sign(np.diff(a)))
    db = np.diff(np.sign(np.diff(b)))
    return float(np.mean((da != 0) == (db != 0)))


def ts_peak_timing_error(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(abs(int(np.argmax(a)) - int(np.argmax(b))))


def ts_peak_magnitude_error(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(abs(np.max(a) - np.max(b)))


def ts_peak_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return ts_peak_timing_error(a, b)


def ts_trough_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(abs(int(np.argmin(a)) - int(np.argmin(b))))


# ---------------------------------------------------------------------------
# Residual structure
# ---------------------------------------------------------------------------
def ts_autocorrelation_lag1(y_true: Any, y_pred: Any) -> float:
    return _acf(_errors(y_true, y_pred), 1)


def ts_autocorrelation_lag2(y_true: Any, y_pred: Any) -> float:
    return _acf(_errors(y_true, y_pred), 2)


def ts_autocorrelation_lag5(y_true: Any, y_pred: Any) -> float:
    return _acf(_errors(y_true, y_pred), 5)


def _pacf(values: np.ndarray, lag: int) -> float:
    if lag <= 0 or lag >= values.size:
        return 0.0
    if lag == 1:
        return _acf(values, 1)
    # The regression behind a partial autocorrelation carries a constant, which
    # is the same demeaning the autocorrelation at lag 1 already applies.  The
    # earlier design matrix had no intercept column, so the estimate drifted
    # with the mean level: shifting the residuals by a constant moved the lag-2
    # value from 0.0613 to 0.5334.
    size = values.size - lag
    y = values[lag:]
    columns = [np.ones(size)]
    columns += [values[lag - i : size + lag - i] for i in range(1, lag + 1)]
    beta, *_ = np.linalg.lstsq(np.column_stack(columns), y, rcond=None)
    return float(beta[-1])


def ts_partial_autocorrelation_lag1(y_true: Any, y_pred: Any) -> float:
    return _pacf(_errors(y_true, y_pred), 1)


def ts_partial_autocorrelation_lag2(y_true: Any, y_pred: Any) -> float:
    return _pacf(_errors(y_true, y_pred), 2)


def ts_durbin_watson(y_true: Any, y_pred: Any) -> float:
    errors = _errors(y_true, y_pred)
    return float(safe_div(np.sum(np.diff(errors) ** 2), np.sum(errors**2)))


def _ljung_box(errors: np.ndarray, lag: int) -> float:
    n = errors.size
    if n <= lag + 1:
        return 0.0
    value = 0.0
    for k in range(1, lag + 1):
        value += _acf(errors, k) ** 2 / max(n - k, 1)
    return float(n * (n + 2.0) * value)


def ts_ljung_box_lag5(y_true: Any, y_pred: Any) -> float:
    return _ljung_box(_errors(y_true, y_pred), 5)


def ts_ljung_box_lag10(y_true: Any, y_pred: Any) -> float:
    return _ljung_box(_errors(y_true, y_pred), 10)


def ts_runs_test(y_true: Any, y_pred: Any) -> float:
    errors = _errors(y_true, y_pred)
    signs = (errors > 0).astype(int)
    runs = _runs(signs)
    n1 = int(signs.sum())
    n0 = signs.size - n1
    if n0 == 0 or n1 == 0:
        return 0.0
    expected = 1.0 + 2.0 * n1 * n0 / signs.size
    variance = 2.0 * n1 * n0 * (2.0 * n1 * n0 - signs.size) / (signs.size**2 * (signs.size - 1))
    return float(safe_div(runs - expected, math.sqrt(max(variance, EPS))))


def ts_white_noise_ratio(y_true: Any, y_pred: Any) -> float:
    errors = _errors(y_true, y_pred)
    if errors.size < 2:
        return 0.0
    return float(safe_div(np.var(errors), np.var(np.diff(errors))))


def ts_spectral_flatness(y_true: Any, y_pred: Any) -> float:
    errors = _errors(y_true, y_pred)
    spectrum = _spectrum(errors)
    spectrum = spectrum[spectrum > 0]
    if spectrum.size == 0:
        return 0.0
    return float(safe_div(np.exp(np.mean(np.log(spectrum))), np.mean(spectrum)))


def ts_spectral_entropy_ts(y_true: Any, y_pred: Any) -> float:
    spectrum = _spectrum(_errors(y_true, y_pred))
    total = spectrum.sum()
    if total <= 0:
        return 0.0
    p = spectrum / total
    masked = p[p > 0]
    return float(-np.sum(masked * np.log2(masked)) / max(math.log2(masked.size), EPS))


def ts_dominant_frequency(y_true: Any, y_pred: Any) -> float:
    spectrum = _spectrum(_errors(y_true, y_pred))
    if spectrum.size < 2:
        return 0.0
    return float(np.argmax(spectrum[1:]) + 1)


def ts_zero_crossing_rate(y_true: Any, y_pred: Any) -> float:
    errors = _errors(y_true, y_pred)
    if errors.size < 2:
        return 0.0
    return float(np.mean(np.sign(errors[1:]) != np.sign(errors[:-1])))


def ts_hurst_exponent(y_true: Any, y_pred: Any) -> float:
    a, _ = _series(y_true, y_pred)
    if a.size < 20:
        return 0.5
    scales = [4, 8, 16, 32]
    values = []
    for scale in scales:
        if scale >= a.size:
            continue
        chunks = [a[i : i + scale] for i in range(0, a.size - scale + 1, scale)]
        ratios = []
        for chunk in chunks:
            mean = chunk.mean()
            deviation = np.cumsum(chunk - mean)
            spread = deviation.max() - deviation.min()
            std = chunk.std()
            if std > 0:
                ratios.append(spread / std)
        if ratios:
            values.append((math.log(scale), math.log(np.mean(ratios))))
    if len(values) < 2:
        return 0.5
    x = np.array([v[0] for v in values])
    y = np.array([v[1] for v in values])
    return float(np.polyfit(x, y, 1)[0])


def ts_detrended_fluctuation(y_true: Any, y_pred: Any) -> float:
    a, _ = _series(y_true, y_pred)
    if a.size < 8:
        return 0.0
    trend = np.polyfit(np.arange(a.size), a, 1)
    residual = a - np.polyval(trend, np.arange(a.size))
    return float(np.sqrt(np.mean(residual**2)))


def ts_slope(y_true: Any, y_pred: Any) -> float:
    a, _ = _series(y_true, y_pred)
    if a.size < 2:
        return 0.0
    return float(np.polyfit(np.arange(a.size), a, 1)[0])


def ts_intercept(y_true: Any, y_pred: Any) -> float:
    a, _ = _series(y_true, y_pred)
    if a.size < 2:
        return 0.0
    return float(np.polyfit(np.arange(a.size), a, 1)[1])


def _trend_residual(values: np.ndarray) -> np.ndarray:
    trend = np.polyfit(np.arange(values.size), values, 1)
    return np.asarray(values - np.polyval(trend, np.arange(values.size)), dtype=float)


def ts_trend_strength(y_true: Any, y_pred: Any) -> float:
    a, _ = _series(y_true, y_pred)
    total = float(np.var(a))
    if total <= 0:
        return 0.0
    return float(1.0 - np.var(_trend_residual(a)) / total)


def ts_seasonality_strength(y_true: Any, y_pred: Any) -> float:
    a, _ = _series(y_true, y_pred)
    if a.size < 8:
        return 0.0
    period = max(2, a.size // 5)
    seasonal = np.array([a[i::period].mean() for i in range(period)])
    fitted = np.tile(seasonal, int(np.ceil(a.size / period)))[: a.size]
    total = float(np.var(a))
    if total <= 0:
        return 0.0
    return float(1.0 - np.var(a - fitted) / total)


def ts_seasonal_amplitude(y_true: Any, y_pred: Any) -> float:
    a, _ = _series(y_true, y_pred)
    if a.size < 8:
        return 0.0
    period = max(2, a.size // 5)
    seasonal = np.array([a[i::period].mean() for i in range(period)])
    return float(seasonal.max() - seasonal.min())


def ts_seasonal_phase(y_true: Any, y_pred: Any) -> float:
    a, _ = _series(y_true, y_pred)
    if a.size < 8:
        return 0.0
    period = max(2, a.size // 5)
    seasonal = np.array([a[i::period].mean() for i in range(period)])
    return float(np.argmax(seasonal))


def ts_autocorrelation_peak(y_true: Any, y_pred: Any) -> float:
    errors = _errors(y_true, y_pred)
    values = [_acf(errors, lag) for lag in range(1, min(11, errors.size))]
    return float(np.max(values)) if values else 0.0


def ts_acf_first_negative(y_true: Any, y_pred: Any) -> float:
    errors = _errors(y_true, y_pred)
    for lag in range(1, min(30, errors.size)):
        if _acf(errors, lag) < 0:
            return float(lag)
    return 0.0


# ---------------------------------------------------------------------------
# Uncertainty
# ---------------------------------------------------------------------------
def _sigma(y_true: Any, y_pred: Any) -> float:
    return float(np.std(_errors(y_true, y_pred), ddof=1)) if np.asarray(y_true).size > 1 else 0.0


def _quantile_forecast(y_true: Any, y_pred: Any, q: float) -> np.ndarray:
    a, b = _series(y_true, y_pred)
    z = NormalDist().inv_cdf(q)
    return np.asarray(b + z * max(_sigma(a, b), EPS))


def _pinball(actual: np.ndarray, forecast: np.ndarray, q: float) -> float:
    error = actual - forecast
    return float(np.mean(np.maximum(q * error, (q - 1.0) * error)))


def ts_prediction_interval_width(y_true: Any, y_pred: Any) -> float:
    return float(2.0 * 1.959963984540054 * _sigma(y_true, y_pred))


def ts_crps_normal_approx(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return _crps_normal(a, b, np.full_like(a, max(_sigma(a, b), EPS)))


def ts_pinball_loss_q10(y_true: Any, y_pred: Any) -> float:
    a, _ = _series(y_true, y_pred)
    return _pinball(a, _quantile_forecast(a, y_pred, 0.1), 0.1)


def ts_pinball_loss_q50(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return _pinball(a, b, 0.5)


def ts_pinball_loss_q90(y_true: Any, y_pred: Any) -> float:
    a, _ = _series(y_true, y_pred)
    return _pinball(a, _quantile_forecast(a, y_pred, 0.9), 0.9)


def ts_quantile_loss_05(y_true: Any, y_pred: Any) -> float:
    a, _ = _series(y_true, y_pred)
    return _pinball(a, _quantile_forecast(a, y_pred, 0.05), 0.05)


def ts_quantile_loss_95(y_true: Any, y_pred: Any) -> float:
    a, _ = _series(y_true, y_pred)
    return _pinball(a, _quantile_forecast(a, y_pred, 0.95), 0.95)


def _interval(a: np.ndarray, b: np.ndarray, alpha: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
    sigma = max(_sigma(a, b), EPS)
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    return b - z * sigma, b + z * sigma


def ts_winkler_score(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    lower, upper = _interval(a, b)
    width = upper - lower
    score = (
        width + (2.0 / 0.1) * (lower - a) * (a < lower) + (2.0 / 0.1) * (a - upper) * (a > upper)
    )
    return float(np.mean(score))


def ts_interval_score_90(y_true: Any, y_pred: Any) -> float:
    return ts_winkler_score(y_true, y_pred)


def ts_coverage_90(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    lower, upper = _interval(a, b)
    return float(np.mean((a >= lower) & (a <= upper)))


def ts_sharpness(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    lower, upper = _interval(a, b)
    return float(np.mean(upper - lower))


def ts_calibration_error(y_true: Any, y_pred: Any) -> float:
    return float(abs(ts_coverage_90(y_true, y_pred) - 0.9))


def ts_brier_forecast(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    labels = (a > np.median(a)).astype(float)
    logits = (b - np.median(b)) / max(np.std(b), EPS)
    p = 1.0 / (1.0 + np.exp(-logits))
    return float(np.mean((p - labels) ** 2))


def ts_log_score_forecast(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    labels = (a > np.median(a)).astype(float)
    logits = (b - np.median(b)) / max(np.std(b), EPS)
    p = np.clip(1.0 / (1.0 + np.exp(-logits)), EPS, 1.0 - EPS)
    return float(-np.mean(labels * np.log(p) + (1.0 - labels) * np.log(1.0 - p)))


# ---------------------------------------------------------------------------
# Error summaries
# ---------------------------------------------------------------------------
def ts_cumulative_error(y_true: Any, y_pred: Any) -> float:
    return float(np.sum(_errors(y_true, y_pred)))


def ts_max_error(y_true: Any, y_pred: Any) -> float:
    return float(np.max(np.abs(_errors(y_true, y_pred))))


def ts_mean_error(y_true: Any, y_pred: Any) -> float:
    return float(np.mean(_errors(y_true, y_pred)))


def ts_error_variance(y_true: Any, y_pred: Any) -> float:
    return float(np.var(_errors(y_true, y_pred)))


def ts_error_skewness(y_true: Any, y_pred: Any) -> float:
    errors = _errors(y_true, y_pred)
    centered = errors - errors.mean()
    m2 = np.mean(centered**2)
    return float(np.mean(centered**3) / m2**1.5) if m2 > 0 else 0.0


def ts_error_kurtosis(y_true: Any, y_pred: Any) -> float:
    errors = _errors(y_true, y_pred)
    centered = errors - errors.mean()
    m2 = np.mean(centered**2)
    return float(np.mean(centered**4) / m2**2 - 3.0) if m2 > 0 else 0.0


def ts_error_autocorrelation(y_true: Any, y_pred: Any) -> float:
    return _acf(_errors(y_true, y_pred), 1)


def ts_error_entropy(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(_entropy(np.sign(b - a)))


def ts_forecast_bias_probability(y_true: Any, y_pred: Any) -> float:
    errors = _errors(y_true, y_pred)
    return float(np.mean(errors > 0))


def ts_forecast_volatility_ratio(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(safe_div(np.std(np.diff(b)), np.std(np.diff(a))))


def ts_forecast_smoothness(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    if a.size < 3:
        return 0.0
    return float(safe_div(np.mean(np.abs(np.diff(b, n=2))), np.mean(np.abs(np.diff(a, n=2)))))


def ts_actual_volatility_ratio(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(safe_div(np.std(a), np.std(b)))


def ts_correlation_forecast(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(np.corrcoef(a, b)[0, 1]) if a.size > 1 else 0.0


def ts_spearman_forecast(y_true: Any, y_pred: Any) -> float:
    from .._utils import pearson, rankdata

    a, b = _series(y_true, y_pred)
    return float(pearson(rankdata(a), rankdata(b)))


def ts_kendall_forecast(y_true: Any, y_pred: Any) -> float:
    from .._utils import kendall_tau_b

    a, b = _series(y_true, y_pred)
    return float(kendall_tau_b(a, b))


def ts_cosine_similarity(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    return float(safe_div(np.sum(a * b), math.sqrt(np.sum(a * a) * np.sum(b * b))))


def ts_r2_forecast(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    total = float(np.sum((a - a.mean()) ** 2))
    if total <= 0:
        return 1.0 if np.allclose(a, b) else 0.0
    return float(1.0 - np.sum((b - a) ** 2) / total)


def ts_explained_variance_forecast(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    residual = b - a
    var_res = float(np.var(residual))
    var_true = float(np.var(a))
    return float(1.0 - safe_div(var_res, var_true))


def ts_dtw_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _series(y_true, y_pred)
    n, m = a.size, b.size
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i, j] = abs(a[i - 1] - b[j - 1]) + min(
                cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1]
            )
    return float(cost[n, m])


def ts_complexity_ratio(y_true: Any, y_pred: Any) -> float:
    from .information import lempel_ziv_complexity

    a, b = _series(y_true, y_pred)
    return float(safe_div(lempel_ziv_complexity(b, b), max(lempel_ziv_complexity(a, a), EPS)))


# ---------------------------------------------------------------------------
# Catalog (100)
# ---------------------------------------------------------------------------
T = CAT.add

T("ts_mae", "mean absolute forecast error", ts_mae, higher_is_better=False)
T("ts_mse", "mean squared forecast error", ts_mse, higher_is_better=False)
T("ts_rmse", "root mean squared forecast error", ts_rmse, higher_is_better=False)
T("ts_mape", "mean absolute percentage error", ts_mape, higher_is_better=False)
T("ts_smape", "symmetric mean absolute percentage error", ts_smape, higher_is_better=False)
T("ts_mase", "mean absolute scaled error", ts_mase, higher_is_better=False)
T("ts_rmsse", "root mean squared scaled error", ts_rmsse, higher_is_better=False)
T(
    "ts_mase_period2",
    "mean absolute scaled error with a lag-2 benchmark",
    ts_mase_period2,
    higher_is_better=False,
)
T("ts_mape_symmetric", "symmetric MAPE", ts_mape_symmetric, higher_is_better=False)
T("ts_wape", "weighted absolute percentage error", ts_wape, higher_is_better=False)
T("ts_msle", "mean squared log error", ts_msle, higher_is_better=False)
T("ts_rmsle", "root mean squared log error", ts_rmsle, higher_is_better=False)
T("ts_rae", "relative absolute error", ts_rae, higher_is_better=False)
T("ts_rse", "relative squared error", ts_rse, higher_is_better=False)
T("ts_nmae", "MAE divided by mean |y|", ts_nmae, higher_is_better=False)
T("ts_nrmse_range", "RMSE divided by the range", ts_nrmse_range, higher_is_better=False)
T("ts_nrmse_std", "RMSE divided by the standard deviation", ts_nrmse_std, higher_is_better=False)
T("ts_nrmse_iqr", "RMSE divided by the IQR", ts_nrmse_iqr, higher_is_better=False)
T("ts_mae_relative", "MAE relative to the mean level", ts_mae_relative, higher_is_better=False)
T("ts_bias", "mean forecast error", ts_bias, higher_is_better=False)
T("ts_median_bias", "median forecast error", ts_median_bias, higher_is_better=False)
T(
    "ts_relative_bias",
    "total error divided by total actual",
    ts_relative_bias,
    higher_is_better=False,
)

T("ts_pocid", "prediction of change in direction", ts_pocid)
T("ts_directional_accuracy", "matching sign of first differences", ts_directional_accuracy)
T(
    "ts_directional_accuracy_weighted",
    "magnitude-weighted directional accuracy",
    ts_directional_accuracy_weighted,
)
T("ts_hit_rate", "share of errors within the median absolute level", ts_hit_rate)
T("ts_theil_u1", "Theil U1 inequality coefficient", ts_theil_u1, higher_is_better=False)
T(
    "ts_theil_u2",
    "Theil U2 compared with the random-walk forecast",
    ts_theil_u2,
    higher_is_better=False,
)
T(
    "ts_theil_u2_naive",
    "Theil U2 against the naive level forecast",
    ts_theil_u2_naive,
    higher_is_better=False,
)
T(
    "ts_naive_forecast_mae",
    "MAE of the naive forecast",
    ts_naive_forecast_mae,
    higher_is_better=False,
)
T(
    "ts_naive_forecast_rmse",
    "RMSE of the naive forecast",
    ts_naive_forecast_rmse,
    higher_is_better=False,
)
T("ts_skill_score_mae", "1 - MAE / naive MAE", ts_skill_score_mae)
T("ts_skill_score_mse", "1 - MSE / naive MSE", ts_skill_score_mse)
T(
    "ts_forecast_bias_ratio",
    "sum of forecasts divided by sum of actuals",
    ts_forecast_bias_ratio,
    higher_is_better=False,
)
T(
    "ts_tracking_signal",
    "cumulative error divided by MAD",
    ts_tracking_signal,
    higher_is_better=False,
)
T(
    "ts_tracking_signal_smoothed",
    "tracking signal of the 3-point moving average",
    ts_tracking_signal_smoothed,
    higher_is_better=False,
)
T("ts_no_change_accuracy", "accuracy at predicting no change", ts_no_change_accuracy)
T("ts_turning_point_accuracy", "accuracy at detecting turning points", ts_turning_point_accuracy)
T(
    "ts_peak_timing_error",
    "distance between actual and forecast peaks",
    ts_peak_timing_error,
    higher_is_better=False,
)
T(
    "ts_peak_magnitude_error",
    "difference between actual and forecast peak values",
    ts_peak_magnitude_error,
    higher_is_better=False,
)
T(
    "ts_peak_distance",
    "index distance between the two peaks",
    ts_peak_distance,
    higher_is_better=False,
)
T(
    "ts_trough_distance",
    "index distance between the two troughs",
    ts_trough_distance,
    higher_is_better=False,
)

T(
    "ts_autocorrelation_lag1",
    "residual autocorrelation at lag 1",
    ts_autocorrelation_lag1,
    higher_is_better=False,
)
T(
    "ts_autocorrelation_lag2",
    "residual autocorrelation at lag 2",
    ts_autocorrelation_lag2,
    higher_is_better=False,
)
T(
    "ts_autocorrelation_lag5",
    "residual autocorrelation at lag 5",
    ts_autocorrelation_lag5,
    higher_is_better=False,
)
T(
    "ts_partial_autocorrelation_lag1",
    "partial residual autocorrelation at lag 1",
    ts_partial_autocorrelation_lag1,
    higher_is_better=False,
)
T(
    "ts_partial_autocorrelation_lag2",
    "partial residual autocorrelation at lag 2",
    ts_partial_autocorrelation_lag2,
    higher_is_better=False,
)
T("ts_durbin_watson", "Durbin-Watson statistic", ts_durbin_watson)
T("ts_ljung_box_lag5", "Ljung-Box statistic with 5 lags", ts_ljung_box_lag5, higher_is_better=False)
T(
    "ts_ljung_box_lag10",
    "Ljung-Box statistic with 10 lags",
    ts_ljung_box_lag10,
    higher_is_better=False,
)
T("ts_runs_test", "standardised runs test of residual signs", ts_runs_test)
T(
    "ts_white_noise_ratio",
    "variance of residuals over variance of their differences",
    ts_white_noise_ratio,
)
T(
    "ts_spectral_flatness",
    "geometric over arithmetic mean of the residual spectrum",
    ts_spectral_flatness,
)
T("ts_spectral_entropy_ts", "normalised spectral entropy of residuals", ts_spectral_entropy_ts)
T("ts_dominant_frequency", "frequency with the largest residual power", ts_dominant_frequency)
T("ts_zero_crossing_rate", "rate at which residuals change sign", ts_zero_crossing_rate)
T("ts_hurst_exponent", "Hurst exponent of the actual series", ts_hurst_exponent)
T(
    "ts_detrended_fluctuation",
    "RMS of the detrended series",
    ts_detrended_fluctuation,
    higher_is_better=False,
)
T("ts_slope", "linear trend slope of the actual series", ts_slope)
T("ts_intercept", "linear trend intercept of the actual series", ts_intercept)
T("ts_trend_strength", "share of variance explained by the linear trend", ts_trend_strength)
T(
    "ts_seasonality_strength",
    "share of variance explained by the seasonal means",
    ts_seasonality_strength,
)
T("ts_seasonal_amplitude", "range of the seasonal means", ts_seasonal_amplitude)
T("ts_seasonal_phase", "index of the strongest seasonal mean", ts_seasonal_phase)
T(
    "ts_autocorrelation_peak",
    "largest residual autocorrelation up to lag 10",
    ts_autocorrelation_peak,
)
T(
    "ts_acf_first_negative",
    "first lag with a negative residual autocorrelation",
    ts_acf_first_negative,
)

T(
    "ts_prediction_interval_width",
    "width of the 95% normal prediction interval",
    ts_prediction_interval_width,
    higher_is_better=False,
)
T(
    "ts_crps_normal_approx",
    "CRPS of a normal forecast",
    ts_crps_normal_approx,
    higher_is_better=False,
)
T(
    "ts_pinball_loss_q10",
    "pinball loss at the 10th percentile",
    ts_pinball_loss_q10,
    higher_is_better=False,
)
T("ts_pinball_loss_q50", "pinball loss at the median", ts_pinball_loss_q50, higher_is_better=False)
T(
    "ts_pinball_loss_q90",
    "pinball loss at the 90th percentile",
    ts_pinball_loss_q90,
    higher_is_better=False,
)
T(
    "ts_quantile_loss_05",
    "quantile loss at the 5th percentile",
    ts_quantile_loss_05,
    higher_is_better=False,
)
T(
    "ts_quantile_loss_95",
    "quantile loss at the 95th percentile",
    ts_quantile_loss_95,
    higher_is_better=False,
)
T(
    "ts_winkler_score",
    "Winkler interval score for a 90% interval",
    ts_winkler_score,
    higher_is_better=False,
)
T(
    "ts_interval_score_90",
    "interval score for a 90% interval",
    ts_interval_score_90,
    higher_is_better=False,
)
T("ts_coverage_90", "empirical coverage of the 90% interval", ts_coverage_90)
T("ts_sharpness", "mean width of the 90% interval", ts_sharpness, higher_is_better=False)
T("ts_calibration_error", "|coverage - 0.9|", ts_calibration_error, higher_is_better=False)
T(
    "ts_brier_forecast",
    "Brier score of the direction forecast",
    ts_brier_forecast,
    higher_is_better=False,
)
T(
    "ts_log_score_forecast",
    "log score of the direction forecast",
    ts_log_score_forecast,
    higher_is_better=False,
)

T("ts_cumulative_error", "sum of forecast errors", ts_cumulative_error, higher_is_better=False)
T("ts_max_error", "largest absolute forecast error", ts_max_error, higher_is_better=False)
T("ts_mean_error", "mean forecast error", ts_mean_error, higher_is_better=False)
T("ts_error_variance", "variance of forecast errors", ts_error_variance, higher_is_better=False)
T("ts_error_skewness", "skewness of forecast errors", ts_error_skewness, higher_is_better=False)
T(
    "ts_error_kurtosis",
    "excess kurtosis of forecast errors",
    ts_error_kurtosis,
    higher_is_better=False,
)
T(
    "ts_error_autocorrelation",
    "autocorrelation of forecast errors",
    ts_error_autocorrelation,
    higher_is_better=False,
)
T("ts_error_entropy", "entropy of the error sign sequence", ts_error_entropy)
T(
    "ts_forecast_bias_probability",
    "share of positive forecast errors",
    ts_forecast_bias_probability,
    higher_is_better=False,
)
T(
    "ts_forecast_volatility_ratio",
    "forecast volatility over actual volatility",
    ts_forecast_volatility_ratio,
)
T(
    "ts_forecast_smoothness",
    "second-difference roughness of the forecast",
    ts_forecast_smoothness,
    higher_is_better=False,
)
T(
    "ts_actual_volatility_ratio",
    "actual volatility over forecast volatility",
    ts_actual_volatility_ratio,
)
T("ts_correlation_forecast", "Pearson correlation of actual and forecast", ts_correlation_forecast)
T("ts_spearman_forecast", "Spearman correlation of actual and forecast", ts_spearman_forecast)
T("ts_kendall_forecast", "Kendall tau of actual and forecast", ts_kendall_forecast)
T("ts_cosine_similarity", "cosine similarity of actual and forecast", ts_cosine_similarity)
T("ts_r2_forecast", "R-squared of the forecast", ts_r2_forecast)
T(
    "ts_explained_variance_forecast",
    "explained variance of the forecast",
    ts_explained_variance_forecast,
)
T("ts_dtw_distance", "dynamic time warping distance", ts_dtw_distance, higher_is_better=False)
T(
    "ts_complexity_ratio",
    "Lempel-Ziv complexity of the forecast over the actual",
    ts_complexity_ratio,
)
