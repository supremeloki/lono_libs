"""Statistics metrics: 100 descriptive, association and effect-size measures.

The family unifies what the 1.x package kept apart: distribution summaries
(mean, median, trimmed means, dispersion, skewness, kurtosis), bivariate
association (Pearson, Spearman, Kendall, Somers, Cramer, distance correlation,
Hoeffding D, Chatterjee xi, lagged cross-correlation) and standardised effect
sizes (Cohen d, Hedges g, Glass delta, Cliff delta, eta/omega/epsilon squared).

Two equal-length numeric vectors are expected; the first vector is the primary
sample for descriptive statistics.
"""

from __future__ import annotations

import math
from typing import Any, Tuple

import numpy as np

from .._utils import check_pair_float, pearson, rankdata, safe_div
from ..registry import Category

CAT = Category("statistics", kind="vectors")


def _pair(y_true: Any, y_pred: Any) -> Tuple[np.ndarray, np.ndarray]:
    a, b = check_pair_float(y_true, y_pred)
    return a.ravel(), b.ravel()


def _x(y_true: Any, y_pred: Any) -> np.ndarray:
    a, _ = _pair(y_true, y_pred)
    return a


def _trimmed(values: np.ndarray, percent: float) -> np.ndarray:
    values = np.sort(values)
    cut = int(math.floor(values.size * percent / 100.0))
    if cut == 0:
        return values
    return values[cut:-cut] if values.size - 2 * cut > 0 else values


def _winsorized(values: np.ndarray, percent: float) -> np.ndarray:
    low, high = np.percentile(values, [percent, 100 - percent])
    return np.asarray(np.clip(values, low, high), dtype=float)


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------
def mean(y_true: Any, y_pred: Any) -> float:
    return float(np.mean(_x(y_true, y_pred)))


def median(y_true: Any, y_pred: Any) -> float:
    return float(np.median(_x(y_true, y_pred)))


def mode(y_true: Any, y_pred: Any) -> float:
    values = _x(y_true, y_pred)
    unique, counts = np.unique(values, return_counts=True)
    return float(unique[int(np.argmax(counts))])


def geometric_mean(y_true: Any, y_pred: Any) -> float:
    values = _x(y_true, y_pred)
    if np.any(values <= 0):
        raise ValueError("geometric mean requires positive values")
    return float(np.exp(np.mean(np.log(values))))


def harmonic_mean(y_true: Any, y_pred: Any) -> float:
    values = _x(y_true, y_pred)
    if np.any(values <= 0):
        raise ValueError("harmonic mean requires positive values")
    return float(values.size / np.sum(1.0 / values))


def trimmed_mean_10(y_true: Any, y_pred: Any) -> float:
    return float(np.mean(_trimmed(_x(y_true, y_pred), 10)))


def trimmed_mean_20(y_true: Any, y_pred: Any) -> float:
    return float(np.mean(_trimmed(_x(y_true, y_pred), 20)))


def winsorized_mean_10(y_true: Any, y_pred: Any) -> float:
    return float(np.mean(_winsorized(_x(y_true, y_pred), 10)))


def winsorized_mean_20(y_true: Any, y_pred: Any) -> float:
    return float(np.mean(_winsorized(_x(y_true, y_pred), 20)))


def midhinge(y_true: Any, y_pred: Any) -> float:
    q1, q3 = np.percentile(_x(y_true, y_pred), [25, 75])
    return float((q1 + q3) / 2.0)


def trimean(y_true: Any, y_pred: Any) -> float:
    q1, q2, q3 = np.percentile(_x(y_true, y_pred), [25, 50, 75])
    return float((q1 + 2 * q2 + q3) / 4.0)


def midrange(y_true: Any, y_pred: Any) -> float:
    values = _x(y_true, y_pred)
    return float((values.min() + values.max()) / 2.0)


def value_range(y_true: Any, y_pred: Any) -> float:
    values = _x(y_true, y_pred)
    return float(values.max() - values.min())


def iqr(y_true: Any, y_pred: Any) -> float:
    q1, q3 = np.percentile(_x(y_true, y_pred), [25, 75])
    return float(q3 - q1)


def percentile_10(y_true: Any, y_pred: Any) -> float:
    return float(np.percentile(_x(y_true, y_pred), 10))


def percentile_25(y_true: Any, y_pred: Any) -> float:
    return float(np.percentile(_x(y_true, y_pred), 25))


def percentile_75(y_true: Any, y_pred: Any) -> float:
    return float(np.percentile(_x(y_true, y_pred), 75))


def percentile_90(y_true: Any, y_pred: Any) -> float:
    return float(np.percentile(_x(y_true, y_pred), 90))


def variance_population(y_true: Any, y_pred: Any) -> float:
    return float(np.var(_x(y_true, y_pred)))


def variance_sample(y_true: Any, y_pred: Any) -> float:
    return float(np.var(_x(y_true, y_pred), ddof=1))


def std_population(y_true: Any, y_pred: Any) -> float:
    return float(np.std(_x(y_true, y_pred)))


def std_sample(y_true: Any, y_pred: Any) -> float:
    return float(np.std(_x(y_true, y_pred), ddof=1))


def mean_absolute_deviation_mean(y_true: Any, y_pred: Any) -> float:
    values = _x(y_true, y_pred)
    return float(np.mean(np.abs(values - values.mean())))


def mean_absolute_deviation_median(y_true: Any, y_pred: Any) -> float:
    values = _x(y_true, y_pred)
    return float(np.mean(np.abs(values - np.median(values))))


def median_absolute_deviation_mean(y_true: Any, y_pred: Any) -> float:
    values = _x(y_true, y_pred)
    return float(np.median(np.abs(values - values.mean())))


def median_absolute_deviation_median(y_true: Any, y_pred: Any) -> float:
    values = _x(y_true, y_pred)
    return float(np.median(np.abs(values - np.median(values))))


def coefficient_of_variation(y_true: Any, y_pred: Any) -> float:
    values = _x(y_true, y_pred)
    return float(safe_div(np.std(values, ddof=1), np.mean(values)))


def robust_coefficient_of_variation(y_true: Any, y_pred: Any) -> float:
    values = _x(y_true, y_pred)
    mad = np.median(np.abs(values - np.median(values)))
    return float(safe_div(mad, np.median(values)))


def quartile_coefficient_of_dispersion(y_true: Any, y_pred: Any) -> float:
    q1, q3 = np.percentile(_x(y_true, y_pred), [25, 75])
    return float(safe_div(q3 - q1, q3 + q1))


def relative_range(y_true: Any, y_pred: Any) -> float:
    values = _x(y_true, y_pred)
    return float(safe_div(values.max() - values.min(), np.mean(values)))


def skewness(y_true: Any, y_pred: Any) -> float:
    values = _x(y_true, y_pred)
    n = values.size
    if n < 3:
        return 0.0
    centered = values - values.mean()
    m2 = np.mean(centered**2)
    if m2 <= 0:
        return 0.0
    g1 = np.mean(centered**3) / m2**1.5
    return float(g1 * np.sqrt(n * (n - 1)) / (n - 2))


def bowley_skewness(y_true: Any, y_pred: Any) -> float:
    q1, q2, q3 = np.percentile(_x(y_true, y_pred), [25, 50, 75])
    return float(safe_div(q3 + q1 - 2 * q2, q3 - q1))


def kurtosis(y_true: Any, y_pred: Any) -> float:
    values = _x(y_true, y_pred)
    centered = values - values.mean()
    m2 = np.mean(centered**2)
    if m2 <= 0:
        return 0.0
    return float(np.mean(centered**4) / m2**2)


def excess_kurtosis(y_true: Any, y_pred: Any) -> float:
    return kurtosis(y_true, y_pred) - 3.0


def sample_gini(y_true: Any, y_pred: Any) -> float:
    values = np.sort(_x(y_true, y_pred))
    n = values.size
    if n < 2 or np.mean(values) <= 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2.0 * np.sum(index * values) / (n * np.sum(values))) - (n + 1.0) / n)


def standard_error_of_mean(y_true: Any, y_pred: Any) -> float:
    values = _x(y_true, y_pred)
    return float(safe_div(np.std(values, ddof=1), np.sqrt(values.size)))


def margin_of_error_95(y_true: Any, y_pred: Any) -> float:
    return float(1.959963984540054 * standard_error_of_mean(y_true, y_pred))


def iqr_over_median(y_true: Any, y_pred: Any) -> float:
    return float(safe_div(iqr(y_true, y_pred), np.median(_x(y_true, y_pred))))


def mad_over_median(y_true: Any, y_pred: Any) -> float:
    return float(
        safe_div(median_absolute_deviation_median(y_true, y_pred), np.median(_x(y_true, y_pred)))
    )


# ---------------------------------------------------------------------------
# Association
# ---------------------------------------------------------------------------
def pearson_correlation(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return pearson(a, b)


def weighted_pearson(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    w = np.abs(a) + 1e-12
    mean_a = np.sum(w * a) / np.sum(w)
    mean_b = np.sum(w * b) / np.sum(w)
    cov = np.sum(w * (a - mean_a) * (b - mean_b)) / np.sum(w)
    var_a = np.sum(w * (a - mean_a) ** 2) / np.sum(w)
    var_b = np.sum(w * (b - mean_b) ** 2) / np.sum(w)
    return float(safe_div(cov, np.sqrt(var_a * var_b)))


def spearman_correlation(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return pearson(rankdata(a), rankdata(b))


def _concordance(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float, float]:
    c = d = ties_a = ties_b = 0.0
    for i in range(a.size - 1):
        da = a[i + 1 :] - a[i]
        db = b[i + 1 :] - b[i]
        c += float(np.sum((da * db) > 0))
        d += float(np.sum((da * db) < 0))
        ties_a += float(np.sum((da == 0) & (db != 0)))
        ties_b += float(np.sum((db == 0) & (da != 0)))
    return c, d, ties_a, ties_b


def kendall_tau_a(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    n = a.size
    if n < 2:
        return 0.0
    c, d, _, _ = _concordance(a, b)
    return float((c - d) / (n * (n - 1) / 2.0))


def kendall_tau_b(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    c, d, ta, tb = _concordance(a, b)
    denom = math.sqrt((c + d + ta) * (c + d + tb))
    return float((c - d) / denom) if denom > 0 else 0.0


def kendall_tau_c(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    n = a.size
    c, d, _, _ = _concordance(a, b)
    m = min(np.unique(a).size, np.unique(b).size)
    if n < 2 or m < 2:
        return 0.0
    return float((c - d) / (n * n * (m - 1) / (2.0 * m)))


def goodman_kruskal_gamma(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    c, d, _, _ = _concordance(a, b)
    return float(safe_div(c - d, c + d))


def somers_d_yx(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    c, d, _, tb = _concordance(a, b)
    return float(safe_div(c - d, c + d + tb))


def somers_d_xy(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    c, d, ta, _ = _concordance(a, b)
    return float(safe_div(c - d, c + d + ta))


def _binary_split(values: np.ndarray) -> np.ndarray:
    return np.asarray(values > np.median(values), dtype=int)


def yule_q(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    x, y = _binary_split(a), _binary_split(b)
    table = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            table[i, j] = np.sum((x == i) & (y == j))
    ad, bc = table[0, 0] * table[1, 1], table[0, 1] * table[1, 0]
    return float(safe_div(ad - bc, ad + bc))


def yule_y(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    x, y = _binary_split(a), _binary_split(b)
    table = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            table[i, j] = np.sum((x == i) & (y == j))
    ad, bc = table[0, 0] * table[1, 1], table[0, 1] * table[1, 0]
    root_ad, root_bc = math.sqrt(max(ad, 0.0)), math.sqrt(max(bc, 0.0))
    return float(safe_div(root_ad - root_bc, root_ad + root_bc))


def phi_coefficient(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return pearson(_binary_split(a), _binary_split(b))


def _chi_square_table(x: np.ndarray, y: np.ndarray) -> Tuple[float, int, int, float]:
    rows = np.unique(x)
    cols = np.unique(y)
    table = np.zeros((rows.size, cols.size))
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            table[i, j] = np.sum((x == r) & (y == c))
    total = table.sum()
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / total
    chi2 = float(np.sum((table - expected) ** 2 / np.maximum(expected, 1e-12)))
    return chi2, rows.size, cols.size, total


def cramers_v(y_true: Any, y_pred: Any, bins: int = 5) -> float:
    a, b = _pair(y_true, y_pred)
    x = np.digitize(a, np.percentile(a, np.linspace(0, 100, bins + 1)[1:-1]))
    y = np.digitize(b, np.percentile(b, np.linspace(0, 100, bins + 1)[1:-1]))
    chi2, r, c, n = _chi_square_table(x, y)
    k = min(r, c) - 1
    return float(math.sqrt(safe_div(chi2, n * k))) if k > 0 else 0.0


def tschuprow_t(y_true: Any, y_pred: Any, bins: int = 5) -> float:
    a, b = _pair(y_true, y_pred)
    x = np.digitize(a, np.percentile(a, np.linspace(0, 100, bins + 1)[1:-1]))
    y = np.digitize(b, np.percentile(b, np.linspace(0, 100, bins + 1)[1:-1]))
    chi2, r, c, n = _chi_square_table(x, y)
    denom = n * math.sqrt(max((r - 1) * (c - 1), 1))
    return float(math.sqrt(safe_div(chi2, denom)))


def contingency_coefficient(y_true: Any, y_pred: Any, bins: int = 5) -> float:
    a, b = _pair(y_true, y_pred)
    x = np.digitize(a, np.percentile(a, np.linspace(0, 100, bins + 1)[1:-1]))
    y = np.digitize(b, np.percentile(b, np.linspace(0, 100, bins + 1)[1:-1]))
    chi2, _, _, n = _chi_square_table(x, y)
    return float(math.sqrt(safe_div(chi2, chi2 + n)))


def point_biserial(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return pearson(a, _binary_split(b).astype(float))


def rank_biserial(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    groups = _binary_split(b)
    ranks = rankdata(a)
    n1 = int(np.sum(groups == 1))
    n0 = int(np.sum(groups == 0))
    if n1 == 0 or n0 == 0:
        return 0.0
    return float((2.0 * np.mean(ranks[groups == 1]) - (a.size + 1)) / n0)


def biserial_correlation(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    groups = _binary_split(b)
    p = float(np.mean(groups))
    if p in (0.0, 1.0):
        return 0.0
    ordinate = math.exp(-0.5 * 0.0**2) / math.sqrt(2 * math.pi)
    return float(pearson(a, groups.astype(float)) * math.sqrt(p * (1 - p)) / ordinate)


def _residualize(values: np.ndarray, control: np.ndarray) -> np.ndarray:
    X = np.column_stack([np.ones_like(control), control])
    beta, *_ = np.linalg.lstsq(X, values, rcond=None)
    return np.asarray(values - X @ beta, dtype=float)


def partial_correlation(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    trend = np.arange(a.size, dtype=float)
    return pearson(_residualize(a, trend), _residualize(b, trend))


def semi_partial_correlation(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    trend = np.arange(a.size, dtype=float)
    return pearson(a, _residualize(b, trend))


def multiple_correlation(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    X = np.column_stack([np.ones_like(b), b, b**2])
    beta, *_ = np.linalg.lstsq(X, a, rcond=None)
    residual = a - X @ beta
    total = float(np.sum((a - a.mean()) ** 2))
    if total <= 0:
        return 0.0
    return float(math.sqrt(max(1.0 - np.sum(residual**2) / total, 0.0)))


def distance_correlation(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    A = np.abs(a[:, None] - a[None, :])
    B = np.abs(b[:, None] - b[None, :])
    A = A - A.mean(axis=0, keepdims=True) - A.mean(axis=1, keepdims=True) + A.mean()
    B = B - B.mean(axis=0, keepdims=True) - B.mean(axis=1, keepdims=True) + B.mean()
    dcov2 = float(np.mean(A * B))
    dvar_a = float(np.mean(A * A))
    dvar_b = float(np.mean(B * B))
    denom = math.sqrt(max(dvar_a * dvar_b, 0.0))
    return float(math.sqrt(max(safe_div(dcov2, denom), 0.0))) if denom > 0 else 0.0


def hoeffding_d(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    n = a.size
    if n < 5:
        return 0.0
    R = rankdata(a)
    S = rankdata(b)
    Q = np.ones(n)
    for i in range(n):
        Q[i] += np.sum((R < R[i]) & (S < S[i]))
    d1 = np.sum((Q - 1) * (Q - 2))
    d2 = np.sum((R - 1) * (R - 2) * (S - 1) * (S - 2))
    d3 = np.sum((R - 2) * (S - 2) * (Q - 1))
    value = (
        30.0
        * ((n - 2) * (n - 3) * d1 + d2 - 2.0 * (n - 2) * d3)
        / (n * (n - 1) * (n - 2) * (n - 3) * (n - 4))
    )
    return float(value)


def chatterjee_xi(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    n = a.size
    if n < 2:
        return 0.0
    order = np.argsort(a, kind="mergesort")
    ranks = rankdata(b)[order]
    total = float(np.sum(np.abs(np.diff(ranks))))
    return float(1.0 - 3.0 * total / (n * n - 1))


def lins_concordance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    mean_a, mean_b = a.mean(), b.mean()
    var_a, var_b = a.var(), b.var()
    cov = float(np.mean((a - mean_a) * (b - mean_b)))
    denom = var_a + var_b + (mean_a - mean_b) ** 2
    return float(2.0 * cov / denom) if denom > 0 else 0.0


def spearman_footrule(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    ra, rb = rankdata(a), rankdata(b)
    max_distance = a.size**2 / 2.0
    return float(safe_div(np.sum(np.abs(ra - rb)), max_distance))


def cross_correlation_lag(y_true: Any, y_pred: Any, lag: int = 1) -> float:
    a, b = _pair(y_true, y_pred)
    if lag > 0:
        return pearson(a[:-lag], b[lag:]) if a.size > lag else 0.0
    if lag < 0:
        return pearson(a[-lag:], b[:lag]) if a.size > -lag else 0.0
    return pearson(a, b)


def autocorrelation_lag(y_true: Any, y_pred: Any, lag: int = 1) -> float:
    a = _x(y_true, y_pred)
    if lag <= 0 or a.size <= lag:
        return 0.0
    return pearson(a[:-lag], a[lag:])


def rolling_correlation(y_true: Any, y_pred: Any, window: int = 10) -> float:
    a, b = _pair(y_true, y_pred)
    if a.size < window or window < 2:
        return 0.0
    values = [pearson(a[i : i + window], b[i : i + window]) for i in range(0, a.size - window + 1)]
    return float(np.mean(values))


# ---------------------------------------------------------------------------
# Effect sizes
# ---------------------------------------------------------------------------
def cohens_d(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    n1, n0 = a.size, b.size
    var1, var0 = a.var(ddof=1), b.var(ddof=1)
    pooled = math.sqrt(((n1 - 1) * var1 + (n0 - 1) * var0) / max(n1 + n0 - 2, 1))
    return float(safe_div(b.mean() - a.mean(), pooled))


def hedges_g(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    correction = 1.0 - 3.0 / (4.0 * (a.size + b.size) - 9.0)
    return float(cohens_d(a, b) * correction)


def glass_delta(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(safe_div(b.mean() - a.mean(), a.std(ddof=1)))


def cliffs_delta(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    greater = sum(float(np.sum(b > value)) for value in a)
    less = sum(float(np.sum(b < value)) for value in a)
    return float((greater - less) / (a.size * b.size))


def _anova(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float, int, float]:
    grand = np.concatenate([a, b]).mean()
    ss_between = a.size * (a.mean() - grand) ** 2 + b.size * (b.mean() - grand) ** 2
    ss_within = np.sum((a - a.mean()) ** 2) + np.sum((b - b.mean()) ** 2)
    ss_total = ss_between + ss_within
    df_between = 1
    df_within = a.size + b.size - 2
    ms_within = ss_within / df_within if df_within > 0 else 0.0
    return ss_between, ss_within, ss_total, df_between, ms_within


def eta_squared(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    ss_between, _, ss_total, _, _ = _anova(a, b)
    return float(safe_div(ss_between, ss_total))


def omega_squared(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    ss_between, _, ss_total, df_between, ms_within = _anova(a, b)
    return float(safe_div(ss_between - df_between * ms_within, ss_total + ms_within))


def epsilon_squared(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    ss_between, _, ss_total, df_between, ms_within = _anova(a, b)
    return float(safe_div(ss_between - df_between * ms_within, ss_total))


# ---------------------------------------------------------------------------
# Catalog (100)
# ---------------------------------------------------------------------------
S = CAT.add

S("mean", "arithmetic mean", mean)
S("median", "50th percentile", median)
S("mode", "most frequent value", mode)
S("geometric_mean", "exp(mean(log(x)))", geometric_mean)
S("harmonic_mean", "n / sum(1/x)", harmonic_mean)
S("trimmed_mean_10", "mean after trimming 10% from each tail", trimmed_mean_10)
S("trimmed_mean_20", "mean after trimming 20% from each tail", trimmed_mean_20)
S("winsorized_mean_10", "mean after winsorizing at 10%", winsorized_mean_10)
S("winsorized_mean_20", "mean after winsorizing at 20%", winsorized_mean_20)
S("midhinge", "(Q1 + Q3) / 2", midhinge)
S("trimean", "(Q1 + 2 Q2 + Q3) / 4", trimean)
S("midrange", "(min + max) / 2", midrange)
S("value_range", "max - min", value_range)
S("iqr", "Q3 - Q1", iqr)
S("percentile_10", "10th percentile", percentile_10)
S("percentile_25", "25th percentile", percentile_25)
S("percentile_75", "75th percentile", percentile_75)
S("percentile_90", "90th percentile", percentile_90)
S("percentile_95", "95th percentile", lambda a, b: float(np.percentile(_x(a, b), 95)))
S("variance_population", "population variance", variance_population)
S("variance_sample", "unbiased sample variance", variance_sample)
S("std_population", "population standard deviation", std_population)
S("std_sample", "sample standard deviation", std_sample)
S("mean_absolute_deviation_mean", "mean |x - mean(x)|", mean_absolute_deviation_mean)
S("mean_absolute_deviation_median", "mean |x - median(x)|", mean_absolute_deviation_median)
S("median_absolute_deviation_mean", "median |x - mean(x)|", median_absolute_deviation_mean)
S("median_absolute_deviation_median", "median |x - median(x)|", median_absolute_deviation_median)
S("coefficient_of_variation", "sample std / mean", coefficient_of_variation)
S("robust_coefficient_of_variation", "MAD / median", robust_coefficient_of_variation)
S("quartile_coefficient_of_dispersion", "(Q3 - Q1) / (Q3 + Q1)", quartile_coefficient_of_dispersion)
S("relative_range", "range / mean", relative_range)
S("skewness", "adjusted Fisher-Pearson skewness", skewness)
S("bowley_skewness", "(Q3 + Q1 - 2Q2) / (Q3 - Q1)", bowley_skewness)
S("kurtosis", "fourth standardised moment", kurtosis)
S("excess_kurtosis", "kurtosis - 3", excess_kurtosis)
S("sample_gini", "Gini mean absolute difference", sample_gini)
S("standard_error_of_mean", "sample std / sqrt(n)", standard_error_of_mean)
S("margin_of_error_95", "1.96 x standard error", margin_of_error_95)
S("iqr_over_median", "IQR / median", iqr_over_median)
S("mad_over_median", "MAD / median", mad_over_median)

S("pearson_correlation", "linear correlation coefficient", pearson_correlation)
S("weighted_pearson", "|x|-weighted linear correlation", weighted_pearson)
S("spearman_correlation", "Pearson correlation of ranks", spearman_correlation)
S("kendall_tau_a", "(C - D) / n(n-1)/2", kendall_tau_a)
S("kendall_tau_b", "(C - D) / sqrt(tied denominators)", kendall_tau_b)
S("kendall_tau_c", "Kendall tau-c for rectangular tables", kendall_tau_c)
S("goodman_kruskal_gamma", "(C - D) / (C + D)", goodman_kruskal_gamma)
S("somers_d_yx", "(C - D) / (C + D + ties_y)", somers_d_yx)
S("somers_d_xy", "(C - D) / (C + D + ties_x)", somers_d_xy)
S("yule_q", "(ad - bc) / (ad + bc) on the median split", yule_q)
S("yule_y", "(sqrt(ad) - sqrt(bc)) / (sqrt(ad) + sqrt(bc))", yule_y)
S("phi_coefficient", "Pearson correlation of two binary splits", phi_coefficient)
S("cramers_v", "Cramer's V on 5x5 quantile bins", cramers_v)
S("tschuprow_t", "Tschuprow's T on 5x5 quantile bins", tschuprow_t)
S("contingency_coefficient", "sqrt(chi2 / (chi2 + n))", contingency_coefficient)
S("point_biserial", "correlation with a median-split binary variable", point_biserial)
S("rank_biserial", "rank-biserial correlation", rank_biserial)
S("biserial_correlation", "biserial correlation with a median split", biserial_correlation)
S("partial_correlation", "correlation after removing a linear trend", partial_correlation)
S("semi_partial_correlation", "correlation of x with detrended y", semi_partial_correlation)
S("multiple_correlation", "R for a quadratic fit of y on x", multiple_correlation)
S("distance_correlation", "distance correlation (Szekely)", distance_correlation)
S("hoeffding_d", "Hoeffding's D dependence measure", hoeffding_d)
S("chatterjee_xi", "Chatterjee's rank correlation xi", chatterjee_xi)
S("lins_concordance", "Lin's concordance correlation coefficient", lins_concordance)
S("spearman_footrule", "normalised rank displacement", spearman_footrule, higher_is_better=False)
S(
    "cross_correlation_lag_0",
    "cross-correlation at lag 0",
    lambda a, b: cross_correlation_lag(a, b, 0),
)
S(
    "cross_correlation_lag_10",
    "cross-correlation at lag 10",
    lambda a, b: cross_correlation_lag(a, b, 10),
)
S(
    "cross_correlation_lag_20",
    "cross-correlation at lag 20",
    lambda a, b: cross_correlation_lag(a, b, 20),
)
for _lag in (1, 2, 3, 4, 5):
    S(
        f"cross_correlation_lag_{_lag}",
        f"cross-correlation at lag {_lag}",
        lambda a, b, k=_lag: cross_correlation_lag(a, b, k),
    )
    S(
        f"cross_correlation_lag_minus_{_lag}",
        f"cross-correlation at lag -{_lag}",
        lambda a, b, k=_lag: cross_correlation_lag(a, b, -k),
    )

for _lag in range(1, 11):
    S(
        f"autocorrelation_lag_{_lag}",
        f"autocorrelation at lag {_lag}",
        lambda a, b, k=_lag: autocorrelation_lag(a, b, k),
    )

for _window in (5, 10, 20, 50):
    S(
        f"rolling_correlation_{_window}",
        f"mean correlation in {_window}-point windows",
        lambda a, b, w=_window: rolling_correlation(a, b, w),
    )

S("cohens_d", "standardised mean difference with pooled SD", cohens_d)
S("hedges_g", "bias-corrected Cohen's d", hedges_g)
S("glass_delta", "standardised mean difference using the first SD", glass_delta)
S("cliffs_delta", "probability-of-superiority effect size", cliffs_delta)
S("eta_squared", "SS_between / SS_total", eta_squared)
S("omega_squared", "unbiased ANOVA effect size", omega_squared)
S("epsilon_squared", "epsilon-squared effect size", epsilon_squared)
