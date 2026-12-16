"""Agreement and reliability metrics: 100 consistency measures.

Two related questions live here.  *Do raters agree?*  Cohen/Fleiss/Randolph
kappa, Gwet AC1/AC2, Scott's pi, PABAK, Krippendorff alpha and ICC.
*Is the instrument reliable?*  Cronbach alpha, KR-20/21, McDonald omega,
split-half coefficients, standard error of measurement and separation indices.

Inputs are either two 1-D rating vectors or one (subjects, raters) matrix.

A few coefficients are statements about exactly two raters - Jaccard and Dice
agreement on a median split, positive/negative agreement, the prevalence and
bias indices.  Given a wider matrix they read the first two columns; the
multi-rater versions of the same idea are the `mean_pairwise_*` metrics.  The
coefficients that generalise - Conger, Gwet, Fleiss, Randolph, PABAK, ICC,
Krippendorff - pool every rater.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any, Callable, List, Tuple

import numpy as np

from .._utils import pearson, rankdata, safe_div
from ..registry import Category

CAT = Category("agreement", kind="ratings")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _matrix(y_true: Any, y_pred: Any) -> np.ndarray:
    """Return the items-by-raters table the agreement formulas expect.

    A 2-D argument is already a complete table — items down the rows, raters
    across the columns — and is used as-is. The registry's shared signature
    still takes two arrays, so when a table is supplied the other argument is
    not read; ``check_metric_inputs`` has already rejected the shape mismatch
    that would make the choice ambiguous. Two flat vectors are the two-rater
    case and are stacked into two columns.
    """

    a = np.asarray(y_true)
    b = np.asarray(y_pred)
    if a.ndim == 2:
        return a.astype(float)
    if b.ndim == 2:
        return b.astype(float)
    if a.shape != b.shape:
        raise ValueError("rating vectors must have the same length")
    return np.column_stack([a.ravel(), b.ravel()]).astype(float)


def _columns(mat: np.ndarray) -> List[np.ndarray]:
    return [mat[:, i] for i in range(mat.shape[1])]


def _pairwise(mat: np.ndarray, fn: Callable[[np.ndarray, np.ndarray], float]) -> float:
    values = [fn(mat[:, i], mat[:, j]) for i, j in combinations(range(mat.shape[1]), 2)]
    return float(np.mean(values)) if values else 0.0


def _confusion(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    labels = np.union1d(np.unique(a), np.unique(b))
    index = {value: i for i, value in enumerate(labels)}
    matrix = np.zeros((labels.size, labels.size))
    for x, y in zip(a.ravel(), b.ravel()):
        matrix[index[x], index[y]] += 1
    return matrix, labels


def _weights(labels: np.ndarray, kind: str, power: float = 2.0) -> np.ndarray:
    k = labels.size
    if kind == "nominal":
        return 1.0 - np.eye(k)
    ranks = np.arange(k, dtype=float)
    diff = np.abs(ranks[:, None] - ranks[None, :])
    if kind == "linear":
        return diff / max(k - 1, 1)
    if kind == "power":
        return (diff / max(k - 1, 1)) ** power
    if kind == "ratio":
        rank = ranks + 1.0
        return np.asarray(((rank[:, None] - rank[None, :]) / (rank[:, None] + rank[None, :])) ** 2)
    raise ValueError(f"unknown weights {kind!r}")


def _kappa(a: np.ndarray, b: np.ndarray, kind: str = "nominal", power: float = 2.0) -> float:
    confusion, labels = _confusion(a, b)
    if labels.size <= 1:
        return 1.0
    n = confusion.sum()
    observed = confusion / n
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    weights = _weights(labels, kind, power)
    denominator = float(np.sum(weights * expected))
    if denominator <= 0:
        return 1.0 if np.allclose(observed, expected) else 0.0
    return float(1.0 - np.sum(weights * observed) / denominator)


def _cohen(a: np.ndarray, b: np.ndarray, kind: str = "nominal", power: float = 2.0) -> float:
    return _kappa(a, b, kind, power)


def _multi_kappa(mat: np.ndarray, kind: str = "nominal", power: float = 2.0) -> float:
    if mat.shape[1] <= 2:
        return _kappa(mat[:, 0], mat[:, 1], kind, power)
    return _pairwise(mat, lambda x, y: _kappa(x, y, kind, power))


def _fleiss_counts(mat: np.ndarray) -> np.ndarray:
    n, m = mat.shape
    labels = np.unique(mat)
    counts = np.zeros((n, labels.size))
    for i, value in enumerate(labels):
        counts[:, i] = np.sum(mat == value, axis=1)
    return counts


def fleiss_kappa(mat: np.ndarray) -> float:
    counts = _fleiss_counts(mat)
    n, m = mat.shape
    if m < 2:
        return 0.0
    p_i = (np.sum(counts**2, axis=1) - m) / (m * (m - 1))
    observed = float(np.mean(p_i))
    p_j = counts.sum(axis=0) / (n * m)
    expected = float(np.sum(p_j**2))
    return float(safe_div(observed - expected, 1.0 - expected))


def _free_marginal(mat: np.ndarray) -> float:
    # Randolph and Brennan-Prediger both build on the agreement over *every*
    # pair of raters, not the first two columns.  Reading only column 0 and 1
    # made a four-rater matrix disagree with `pabak`, which measures the same
    # observed agreement.
    observed = _observe(mat)
    labels = np.unique(mat)
    k = max(labels.size, 2)
    return float((observed - 1.0 / k) / (1.0 - 1.0 / k))


def _conger(mat: np.ndarray) -> float:
    # Conger's kappa pools the marginals over all raters.  Averaging the
    # pairwise values instead weights every rater pair equally and uses a
    # different chance correction, so the two disagree once m > 2.
    labels = np.unique(mat)
    observed = _observe(mat)
    p = np.array([np.mean(mat == value) for value in labels])
    expected = float(np.sum(p**2))
    return float(safe_div(observed - expected, 1.0 - expected))


def _gwet(mat: np.ndarray, weighted: bool = False) -> float:
    # Gwet's coefficients also pool the marginals; the two-rater formula below
    # is the m = 2 case of this one.
    labels = np.unique(mat)
    k = max(labels.size, 2)
    p = np.array([np.mean(mat == value) for value in labels])
    if not weighted:
        observed = _observe(mat)
        expected = float(np.sum(p * (1.0 - p)) / (k - 1)) if k > 1 else 0.0
    else:
        weights = _weights(labels, "linear")
        index = {value: i for i, value in enumerate(labels)}
        pairs = list(combinations(range(mat.shape[1]), 2))
        # AC2 uses agreement weights, 1 - w, not the disagreement weights that
        # weighted kappa uses.  Feeding disagreement straight into the
        # agreement formula scored perfect agreement at -0.66.
        observed = float(
            np.mean(
                [
                    1.0
                    - np.mean(
                        [
                            weights[index[mat[row, i]], index[mat[row, j]]]
                            for row in range(mat.shape[0])
                        ]
                    )
                    for i, j in pairs
                ]
            )
        )
        expected = float(np.sum((1.0 - weights) * np.outer(p, p)))
    return float(safe_div(observed - expected, 1.0 - expected))


def krippendorff_alpha(mat: np.ndarray, distance: str = "nominal") -> float:
    values = np.asarray(mat, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    n, m = values.shape
    if n == 0 or m < 2:
        return 0.0
    labels = np.unique(values)
    k = labels.size
    if k <= 1:
        return 1.0
    index = {value: i for i, value in enumerate(labels)}
    coincidence = np.zeros((k, k))
    for row in range(n):
        counts = np.zeros(k)
        for value in values[row]:
            counts[index[value]] += 1.0
        raters = counts.sum()
        if raters < 2:
            continue
        # o_ck = n_c n_k / (m - 1) off the diagonal and n_c (n_c - 1) / (m - 1)
        # on it.  The old loop skipped i == j, which threw away every pair of
        # raters who agreed, so alpha read 0 for perfect agreement.
        coincidence += (np.outer(counts, counts) - np.diag(counts)) / (raters - 1.0)
    total = coincidence.sum()
    if total <= 0:
        return 0.0
    if distance == "nominal":
        delta = 1.0 - np.eye(k)
    elif distance == "ordinal":
        ranks = np.arange(k, dtype=float)
        delta = np.abs(ranks[:, None] - ranks[None, :]) ** 2
    elif distance == "interval":
        delta = (labels[:, None] - labels[None, :]) ** 2
    elif distance == "ratio":
        denom = labels[:, None] + labels[None, :]
        delta = ((labels[:, None] - labels[None, :]) / np.where(denom == 0, 1, denom)) ** 2
    elif distance == "ordinal_absolute":
        ranks = np.arange(k, dtype=float)
        delta = np.abs(ranks[:, None] - ranks[None, :])
    elif distance == "interval_absolute":
        delta = np.abs(labels[:, None] - labels[None, :])
    elif distance == "ratio_absolute":
        denom = labels[:, None] + labels[None, :]
        delta = np.abs((labels[:, None] - labels[None, :]) / np.where(denom == 0, 1, denom))
    elif distance == "nominal_binary":
        delta = 1.0 - np.eye(k)
    else:
        raise ValueError(f"unknown distance {distance!r}")
    observed = float(np.sum(coincidence * delta) / total)
    marginals = coincidence.sum(axis=1)
    expected = float(np.sum(np.outer(marginals, marginals) * delta) / (total * (total - 1)))
    return float(1.0 - safe_div(observed, expected))


def _anova(
    mat: np.ndarray,
) -> Tuple[int, int, float, float, float, float, float, float, float]:
    n, k = mat.shape
    grand = mat.mean()
    row_means = mat.mean(axis=1)
    col_means = mat.mean(axis=0)
    ss_rows = k * np.sum((row_means - grand) ** 2)
    ss_cols = n * np.sum((col_means - grand) ** 2)
    ss_total = np.sum((mat - grand) ** 2)
    ss_error = max(ss_total - ss_rows - ss_cols, 0.0)
    df_rows, df_cols, df_error = n - 1, k - 1, (n - 1) * (k - 1)
    ms_rows = ss_rows / df_rows if df_rows > 0 else 0.0
    ms_cols = ss_cols / df_cols if df_cols > 0 else 0.0
    ms_error = ss_error / df_error if df_error > 0 else 0.0
    return n, k, ss_rows, ss_cols, ss_total, ss_error, ms_rows, ms_cols, ms_error


def _icc(mat: np.ndarray, model: str = "2", unit: str = "single") -> float:
    n, k, _, _, _, _, ms_rows, ms_cols, ms_error = _anova(mat)
    if k < 2:
        return 0.0
    if model == "1":
        denominator = ms_rows + (k - 1) * ms_error
        value = (ms_rows - ms_error) / denominator if denominator > 0 else 0.0
        if unit == "average":
            value = (ms_rows - ms_error) / ms_rows if ms_rows > 0 else 0.0
        return float(value)
    if model == "3":
        numerator = ms_rows - ms_error
        denominator = ms_rows + (k - 1) * ms_error
        single = numerator / denominator if denominator > 0 else 0.0
        average = numerator / ms_rows if ms_rows > 0 else 0.0
        return float(single if unit == "single" else average)
    numerator = ms_rows - ms_error
    if unit == "single":
        denominator = ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n
    else:
        denominator = ms_rows + (ms_cols - ms_error) / n
    return float(numerator / denominator) if denominator > 0 else 0.0


def _cronbach(mat: np.ndarray, standardized: bool = False) -> float:
    n, k = mat.shape
    if k < 2:
        return 0.0
    item_variance = np.var(mat, axis=0, ddof=1)
    total_variance = np.var(mat.sum(axis=1), ddof=1)
    if standardized:
        correlations = [pearson(mat[:, i], mat[:, j]) for i, j in combinations(range(k), 2)]
        mean_r = float(np.mean(correlations)) if correlations else 0.0
        return float(safe_div(k * mean_r, 1.0 + (k - 1) * mean_r))
    # The second positional argument of safe_div is the denominator.  It used to
    # be 0.0 here, so every call was 0/0 and alpha came back as 0 for every
    # input - and so did the SEM, the error variance and the separation indices
    # built on it.
    if total_variance <= 0:
        return 0.0
    return float(k / (k - 1) * (1.0 - float(np.sum(item_variance)) / total_variance))


def _bland_altman(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b = mat[:, 0], mat[:, 1]
    diff = a - b
    return a, b, diff


# ---------------------------------------------------------------------------
# Extended helpers
# ---------------------------------------------------------------------------
def _row_agreement(row: np.ndarray) -> float:
    m = row.size
    pairs = list(combinations(range(m), 2))
    if not pairs:
        return 1.0
    return float(np.mean([row[i] == row[j] for i, j in pairs]))


def _observe(mat: np.ndarray) -> float:
    return float(np.mean([_row_agreement(mat[i]) for i in range(mat.shape[0])]))


def _expected_fleiss(mat: np.ndarray) -> float:
    counts = _fleiss_counts(mat)
    n, m = mat.shape
    p = counts.sum(axis=0) / (n * m)
    return float(np.sum(p**2))


def _set_agreement(mat: np.ndarray, kind: str) -> float:
    if mat.shape[1] < 2:
        return 0.0
    a, b = mat[:, 0], mat[:, 1]
    threshold = np.median(np.concatenate([a, b]))
    x = a > threshold
    y = b > threshold
    inter = float(np.sum(x & y))
    union = float(np.sum(x | y))
    if kind == "jaccard":
        return float(safe_div(inter, union))
    return float(safe_div(2.0 * inter, x.sum() + y.sum()))


def _kendall_w(mat: np.ndarray, corrected: bool = False) -> float:
    n, m = mat.shape
    if n < 2 or m < 2:
        return 0.0
    ranks = np.column_stack([rankdata(mat[:, j]) for j in range(m)])
    totals = ranks.sum(axis=1)
    mean_total = totals.mean()
    s = float(np.sum((totals - mean_total) ** 2))
    tie_term = 0.0
    if corrected:
        for j in range(m):
            _, counts = np.unique(mat[:, j], return_counts=True)
            tie_term += float(np.sum(counts**3 - counts))
    denom = m**2 * (n**3 - n) - m * tie_term
    return float(safe_div(12.0 * s, denom))


def _rwg(mat: np.ndarray, item: int = 0) -> float:
    values = mat[:, item]
    m = values.size
    if m < 2:
        return 0.0
    observed = float(np.var(values, ddof=1))
    a = max(np.unique(mat).size, 2)
    expected = (a**2 - 1) / 12.0
    if expected <= 0:
        return 0.0
    return float(1.0 - observed / expected)


def _adm(mat: np.ndarray) -> float:
    return float(np.mean(np.abs(mat - mat.mean(axis=1, keepdims=True))))


def _awg(mat: np.ndarray) -> float:
    return float(np.mean([_rwg(mat, i) for i in range(mat.shape[1])]))


def _lambda(mat: np.ndarray) -> float:
    if mat.shape[1] < 2:
        return 0.0
    a, b = mat[:, 0], mat[:, 1]
    labels, counts = np.unique(b, return_counts=True)
    base_error = float(a.size - counts.max())

    def modal(values: Any) -> Any:
        vals, freq = np.unique(values, return_counts=True)
        return vals[int(np.argmax(freq))]

    error = 0.0
    for value in np.unique(a):
        mask = a == value
        if mask.sum() == 0:
            continue
        error += float(mask.sum() - np.sum(b[mask] == modal(b[mask])))
    return float(safe_div(base_error - error, base_error))


def _tau(mat: np.ndarray) -> float:
    if mat.shape[1] < 2:
        return 0.0
    a, b = mat[:, 0], mat[:, 1]
    _, counts = np.unique(b, return_counts=True)
    n = b.size
    base = 1.0 - float(np.sum((counts / n) ** 2))
    conditional = 0.0
    for value in np.unique(a):
        mask = a == value
        sub = b[mask]
        _, sub_counts = np.unique(sub, return_counts=True)
        conditional += (sub.size / n) * (1.0 - float(np.sum((sub_counts / sub.size) ** 2)))
    return float(safe_div(base - conditional, base))


def _loa(mat: np.ndarray, sign: int) -> float:
    diff = mat[:, 0] - mat[:, 1]
    return float(diff.mean() + sign * 1.959963984540054 * diff.std(ddof=1))


def _within_loa(mat: np.ndarray) -> float:
    diff = mat[:, 0] - mat[:, 1]
    width = 1.959963984540054 * diff.std(ddof=1)
    return float(np.mean(np.abs(diff - diff.mean()) <= width))


def _proportional_bias(mat: np.ndarray) -> float:
    diff = mat[:, 0] - mat[:, 1]
    avg = (mat[:, 0] + mat[:, 1]) / 2.0
    return float(_slope(avg, diff))


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return 0.0
    xm, ym = x.mean(), y.mean()
    denom = float(np.sum((x - xm) ** 2))
    return float(safe_div(np.sum((x - xm) * (y - ym)), denom))


def _pair_kappas(mat: np.ndarray) -> List[float]:
    return [_kappa(mat[:, i], mat[:, j]) for i, j in combinations(range(mat.shape[1]), 2)]


def _extreme_kappa(mat: np.ndarray, fn: Callable[[List[float]], float]) -> float:
    values = _pair_kappas(mat)
    return float(fn(values)) if values else 0.0


def _std_kappa(mat: np.ndarray) -> float:
    values = _pair_kappas(mat)
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def _mean_pairwise(mat: np.ndarray, fn: Callable[[np.ndarray, np.ndarray], float]) -> float:
    values = [fn(mat[:, i], mat[:, j]) for i, j in combinations(range(mat.shape[1]), 2)]
    return float(np.mean(values)) if values else 0.0


def _specific_agreement(mat: np.ndarray, value: int) -> float:
    a, b = mat[:, 0], mat[:, 1]
    both = float(np.mean((a == value) & (b == value)))
    either = float(np.mean(a == value) + np.mean(b == value))
    return float(safe_div(2.0 * both, either))


def _prevalence_index(mat: np.ndarray) -> float:
    a, b = mat[:, 0], mat[:, 1]
    threshold = np.median(np.concatenate([a, b]))
    return float(abs(np.mean(a > threshold) - np.mean(b > threshold)))


def _drop_item(mat: np.ndarray, fn: Callable[[List[float]], float]) -> float:
    k = mat.shape[1]
    if k < 3:
        return _cronbach(mat)
    values = [_cronbach(np.delete(mat, i, axis=1)) for i in range(k)]
    return float(fn(values))


def _split_scores(mat: np.ndarray, kind: str) -> Tuple[np.ndarray, np.ndarray]:
    k = mat.shape[1]
    if kind == "odd_even":
        first = mat[:, 0::2].sum(axis=1)
        second = mat[:, 1::2].sum(axis=1)
    else:
        half = max(k // 2, 1)
        first = mat[:, :half].sum(axis=1)
        second = mat[:, half:].sum(axis=1)
    return first, second


def _split_correlation(mat: np.ndarray, kind: str) -> float:
    first, second = _split_scores(mat, kind)
    return pearson(first, second)


def _spearman_brown(mat: np.ndarray) -> float:
    r = _split_correlation(mat, "halves")
    return float(safe_div(2.0 * r, 1.0 + r))


def _split_reliability(mat: np.ndarray, kind: str) -> float:
    r = _split_correlation(mat, kind)
    return float(safe_div(2.0 * r, 1.0 + r))


def _guttman(mat: np.ndarray) -> float:
    k = mat.shape[1]
    if k < 3:
        return _cronbach(mat)
    first, second = _split_scores(mat, "odd_even")
    total = mat.sum(axis=1)
    total_var = float(np.var(total, ddof=1))
    if total_var <= 0:
        return 0.0
    first_var = float(np.var(first, ddof=1))
    second_var = float(np.var(second, ddof=1))
    return float(2.0 * (1.0 - (first_var + second_var) / total_var))


def _kr20(mat: np.ndarray) -> float:
    k = mat.shape[1]
    if k < 2:
        return 0.0
    p = np.clip(mat.mean(axis=0), 1e-12, 1 - 1e-12)
    total = mat.sum(axis=1)
    # p(1 - p) is a population variance, so the total score has to use the same
    # convention: with ddof=1 a perfectly reliable four-item test scored 1.008.
    total_var = float(np.var(total))
    if total_var <= 0:
        return 0.0
    return float(k / (k - 1) * (1.0 - np.sum(p * (1.0 - p)) / total_var))


def _kr21(mat: np.ndarray) -> float:
    k = mat.shape[1]
    if k < 2:
        return 0.0
    total = mat.sum(axis=1)
    mean_total = float(total.mean())
    total_var = float(np.var(total))
    if total_var <= 0:
        return 0.0
    return float(k / (k - 1) * (1.0 - mean_total * (k - mean_total) / (k * total_var)))


def _omega(mat: np.ndarray) -> float:
    k = mat.shape[1]
    if k < 2:
        return 0.0
    centered = mat - mat.mean(axis=0)
    std = centered.std(axis=0, ddof=1)
    if not np.all(std > 0):
        # A constant item has no variance, so its correlation with every other
        # item is undefined and omega is not identified.  Substituting 1.0 for
        # the zero std still made ``np.corrcoef`` divide by zero: it printed a
        # RuntimeWarning and the NaN it produced was discarded by
        # ``nan_to_num``, so the caller saw 0.0 and a warning pointing inside
        # NumPy.  Return the same 0.0 without the warning.
        return 0.0
    Z = centered / std
    R = np.corrcoef(Z, rowvar=False)
    R = np.nan_to_num(R)
    values, vectors = np.linalg.eigh(R)
    order = np.argsort(values)[::-1]
    values = values[order]
    vectors = vectors[:, order]
    loadings = np.sqrt(np.clip(values[0], 0, None)) * vectors[:, 0]
    common = float(np.sum(loadings) ** 2)
    unique = float(np.sum(1.0 - loadings**2))
    return float(safe_div(common, common + unique))


def _mean_inter_item(mat: np.ndarray) -> float:
    k = mat.shape[1]
    if k < 2:
        return 0.0
    values = [pearson(mat[:, i], mat[:, j]) for i, j in combinations(range(k), 2)]
    return float(np.mean(values)) if values else 0.0


def _item_total(mat: np.ndarray, rest: bool = False) -> float:
    k = mat.shape[1]
    if k < 2:
        return 0.0
    total = mat.sum(axis=1)
    values = []
    for i in range(k):
        criterion = total - mat[:, i] if rest else total
        values.append(pearson(mat[:, i], criterion))
    return float(np.mean(values))


def _sem(mat: np.ndarray, relative: bool = False) -> float:
    total = mat.sum(axis=1)
    sd = float(np.std(total, ddof=1))
    value = sd * math.sqrt(max(1.0 - _cronbach(mat), 0.0))
    return float(safe_div(value, sd) if relative else value)


def _total_variance(mat: np.ndarray) -> float:
    return float(np.var(mat.sum(axis=1), ddof=1))


def _error_variance(mat: np.ndarray) -> float:
    return float(_total_variance(mat) * max(1.0 - _cronbach(mat), 0.0))


def _signal_noise(mat: np.ndarray) -> float:
    error = _error_variance(mat)
    true = _total_variance(mat) - error
    return float(safe_div(max(true, 0.0), error))


def _separation(mat: np.ndarray, persons: bool = True) -> float:
    error = math.sqrt(max(_error_variance(mat), 0.0))
    if persons:
        true_sd = math.sqrt(max(_total_variance(mat) - _error_variance(mat), 0.0))
    else:
        item_means = mat.mean(axis=0)
        n = mat.shape[0]
        true_sd = math.sqrt(max(float(np.var(item_means, ddof=1)) * n, 0.0))
    return float(safe_div(true_sd, error))


def _separation_reliability(mat: np.ndarray, persons: bool = True) -> float:
    g = _separation(mat, persons)
    return float(safe_div(g * g, 1.0 + g * g))


# ---------------------------------------------------------------------------
# Catalog (100)
# ---------------------------------------------------------------------------
A = CAT.add

A(
    "cohen_kappa_raters",
    "Cohen's kappa for two raters",
    lambda a, b: _cohen(_matrix(a, b)[:, 0], _matrix(a, b)[:, 1]),
)
A(
    "weighted_kappa_linear",
    "linearly weighted kappa",
    lambda a, b: _kappa(_matrix(a, b)[:, 0], _matrix(a, b)[:, 1], "linear"),
)
A(
    "weighted_kappa_quadratic",
    "quadratically weighted kappa",
    lambda a, b: _kappa(_matrix(a, b)[:, 0], _matrix(a, b)[:, 1], "power", 2.0),
)
A(
    "weighted_kappa_ratio",
    "ratio-weighted kappa",
    lambda a, b: _kappa(_matrix(a, b)[:, 0], _matrix(a, b)[:, 1], "ratio"),
)
A(
    "kappa_weight_p3",
    "kappa with |i-j|^3 weights",
    lambda a, b: _kappa(_matrix(a, b)[:, 0], _matrix(a, b)[:, 1], "power", 3.0),
)
A(
    "kappa_weight_p4",
    "kappa with |i-j|^4 weights",
    lambda a, b: _kappa(_matrix(a, b)[:, 0], _matrix(a, b)[:, 1], "power", 4.0),
)
A(
    "kappa_weight_p5",
    "kappa with |i-j|^5 weights",
    lambda a, b: _kappa(_matrix(a, b)[:, 0], _matrix(a, b)[:, 1], "power", 5.0),
)
A(
    "kappa_weight_p6",
    "kappa with |i-j|^6 weights",
    lambda a, b: _kappa(_matrix(a, b)[:, 0], _matrix(a, b)[:, 1], "power", 6.0),
)
A(
    "pabak",
    "prevalence-adjusted bias-adjusted kappa",
    lambda a, b: 2.0 * _observe(_matrix(a, b)) - 1.0,
)

A("scotts_pi", "Scott's pi", lambda a, b: _conger(_matrix(a, b)))
A("fleiss_kappa", "Fleiss' kappa for multiple raters", lambda a, b: fleiss_kappa(_matrix(a, b)))
A("randolph_kappa", "Randolph's free-marginal kappa", lambda a, b: _free_marginal(_matrix(a, b)))
A(
    "brennan_prediger",
    "Brennan-Prediger free-marginal kappa",
    lambda a, b: _free_marginal(_matrix(a, b)),
)
A("conger_kappa", "Conger's kappa for multiple raters", lambda a, b: _conger(_matrix(a, b)))
A("gwet_ac1", "Gwet's AC1 agreement coefficient", lambda a, b: _gwet(_matrix(a, b), False))
A("gwet_ac2", "Gwet's AC2 weighted agreement coefficient", lambda a, b: _gwet(_matrix(a, b), True))
A("observed_agreement", "proportion of identical ratings", lambda a, b: _observe(_matrix(a, b)))
A(
    "expected_agreement",
    "chance agreement from Fleiss marginals",
    lambda a, b: _expected_fleiss(_matrix(a, b)),
)
A(
    "jaccard_agreement",
    "Jaccard agreement on a median split",
    lambda a, b: _set_agreement(_matrix(a, b), "jaccard"),
)
A(
    "dice_agreement",
    "Dice agreement on a median split",
    lambda a, b: _set_agreement(_matrix(a, b), "dice"),
)
A(
    "kendall_w",
    "Kendall's coefficient of concordance",
    lambda a, b: _kendall_w(_matrix(a, b), corrected=False),
)
A(
    "kendall_w_corrected",
    "tie-corrected Kendall's W",
    lambda a, b: _kendall_w(_matrix(a, b), corrected=True),
)
A("rwg", "within-group agreement for one item", lambda a, b: _rwg(_matrix(a, b)))
A(
    "rwg_j",
    "mean within-group agreement across items",
    lambda a, b: float(np.mean([_rwg(_matrix(a, b), i) for i in range(_matrix(a, b).shape[1])])),
)
A("adm", "average deviation measure", lambda a, b: _adm(_matrix(a, b)))
A("awg", "average within-group agreement", lambda a, b: _awg(_matrix(a, b)))
A(
    "goodman_kruskal_lambda",
    "Goodman-Kruskal lambda for agreement",
    lambda a, b: _lambda(_matrix(a, b)),
)
A("goodman_kruskal_tau", "Goodman-Kruskal tau for agreement", lambda a, b: _tau(_matrix(a, b)))

A(
    "krippendorff_alpha_nominal",
    "Krippendorff alpha, nominal metric",
    lambda a, b: krippendorff_alpha(_matrix(a, b), "nominal"),
)
A(
    "krippendorff_alpha_ordinal",
    "Krippendorff alpha, ordinal metric",
    lambda a, b: krippendorff_alpha(_matrix(a, b), "ordinal"),
)
A(
    "krippendorff_alpha_interval",
    "Krippendorff alpha, interval metric",
    lambda a, b: krippendorff_alpha(_matrix(a, b), "interval"),
)
A(
    "krippendorff_alpha_ratio",
    "Krippendorff alpha, ratio metric",
    lambda a, b: krippendorff_alpha(_matrix(a, b), "ratio"),
)
A(
    "krippendorff_alpha_ordinal_absolute",
    "Krippendorff alpha, absolute ordinal differences",
    lambda a, b: krippendorff_alpha(_matrix(a, b), "ordinal_absolute"),
)
A(
    "krippendorff_alpha_interval_absolute",
    "Krippendorff alpha, absolute interval differences",
    lambda a, b: krippendorff_alpha(_matrix(a, b), "interval_absolute"),
)
A(
    "krippendorff_alpha_ratio_absolute",
    "Krippendorff alpha, absolute ratio differences",
    lambda a, b: krippendorff_alpha(_matrix(a, b), "ratio_absolute"),
)
A(
    "krippendorff_alpha_binary",
    "Krippendorff alpha, binary metric",
    lambda a, b: krippendorff_alpha(_matrix(a, b), "nominal_binary"),
)

A(
    "icc_1_1",
    "ICC(1,1) single rater, one-way random",
    lambda a, b: _icc(_matrix(a, b), "1", "single"),
)
A(
    "icc_1_k",
    "ICC(1,k) average rater, one-way random",
    lambda a, b: _icc(_matrix(a, b), "1", "average"),
)
A(
    "icc_2_1",
    "ICC(2,1) single rater, two-way random",
    lambda a, b: _icc(_matrix(a, b), "2", "single"),
)
A(
    "icc_2_k",
    "ICC(2,k) average rater, two-way random",
    lambda a, b: _icc(_matrix(a, b), "2", "average"),
)
A(
    "icc_3_1",
    "ICC(3,1) single rater, two-way mixed",
    lambda a, b: _icc(_matrix(a, b), "3", "single"),
)
A(
    "icc_3_k",
    "ICC(3,k) average rater, two-way mixed",
    lambda a, b: _icc(_matrix(a, b), "3", "average"),
)
A(
    "icc_absolute_agreement",
    "ICC absolute agreement, single rater",
    lambda a, b: _icc(_matrix(a, b), "2", "single"),
)
A(
    "icc_consistency",
    "ICC consistency, single rater",
    lambda a, b: _icc(_matrix(a, b), "3", "single"),
)
A(
    "icc_2_k_absolute",
    "ICC(2,k) average rater absolute agreement",
    lambda a, b: _icc(_matrix(a, b), "2", "average"),
)
A(
    "icc_3_k_consistency",
    "ICC(3,k) average rater consistency",
    lambda a, b: _icc(_matrix(a, b), "3", "average"),
)
A(
    "rho_agreement",
    "Spearman correlation between two raters",
    lambda a, b: pearson(rankdata(_matrix(a, b)[:, 0]), rankdata(_matrix(a, b)[:, 1])),
)

A(
    "bland_altman_bias",
    "mean difference between two raters",
    lambda a, b: float(np.mean(_bland_altman(_matrix(a, b))[2])),
)
A(
    "bland_altman_sd",
    "standard deviation of rater differences",
    lambda a, b: float(np.std(_bland_altman(_matrix(a, b))[2], ddof=1)),
)
A("bland_altman_lower_loa", "lower 95% limit of agreement", lambda a, b: _loa(_matrix(a, b), -1))
A("bland_altman_upper_loa", "upper 95% limit of agreement", lambda a, b: _loa(_matrix(a, b), 1))
A(
    "bland_altman_within_loa",
    "fraction of differences inside the limits",
    lambda a, b: _within_loa(_matrix(a, b)),
)
A(
    "bland_altman_proportional_bias",
    "slope of difference on mean rating",
    lambda a, b: _proportional_bias(_matrix(a, b)),
)

A(
    "mean_pairwise_kappa",
    "mean Cohen's kappa over rater pairs",
    lambda a, b: _multi_kappa(_matrix(a, b)),
)
A(
    "max_pairwise_kappa",
    "largest Cohen's kappa over rater pairs",
    lambda a, b: _extreme_kappa(_matrix(a, b), max),
)
A(
    "min_pairwise_kappa",
    "smallest Cohen's kappa over rater pairs",
    lambda a, b: _extreme_kappa(_matrix(a, b), min),
)
A(
    "std_pairwise_kappa",
    "spread of Cohen's kappa over rater pairs",
    lambda a, b: _std_kappa(_matrix(a, b)),
)
A(
    "mean_pairwise_percent_agreement",
    "mean percent agreement over rater pairs",
    lambda a, b: _mean_pairwise(_matrix(a, b), lambda x, y: _observe(np.column_stack([x, y]))),
)
A(
    "mean_pairwise_jaccard",
    "mean Jaccard agreement over rater pairs",
    lambda a, b: _mean_pairwise(
        _matrix(a, b), lambda x, y: _set_agreement(np.column_stack([x, y]), "jaccard")
    ),
)
A(
    "mean_pairwise_dice",
    "mean Dice agreement over rater pairs",
    lambda a, b: _mean_pairwise(
        _matrix(a, b), lambda x, y: _set_agreement(np.column_stack([x, y]), "dice")
    ),
)
A(
    "mean_pairwise_icc",
    "mean ICC(2,1) over rater pairs",
    lambda a, b: _mean_pairwise(
        _matrix(a, b), lambda x, y: _icc(np.column_stack([x, y]), "2", "single")
    ),
)

A("percent_agreement", "observed percent agreement", lambda a, b: _observe(_matrix(a, b)))
A(
    "positive_agreement",
    "agreement on the positive median split",
    lambda a, b: _specific_agreement(_matrix(a, b), 1),
)
A(
    "negative_agreement",
    "agreement on the negative median split",
    lambda a, b: _specific_agreement(_matrix(a, b), 0),
)
A(
    "balanced_agreement",
    "mean of positive and negative agreement",
    lambda a, b: (
        (_specific_agreement(_matrix(a, b), 1) + _specific_agreement(_matrix(a, b), 0)) / 2.0
    ),
)
A(
    "prevalence_index",
    "difference in positive rating rates",
    lambda a, b: _prevalence_index(_matrix(a, b)),
)
A(
    "bias_index",
    "difference in mean ratings",
    lambda a, b: float(abs(np.mean(_matrix(a, b)[:, 0]) - np.mean(_matrix(a, b)[:, 1]))),
)

A("cronbach_alpha", "Cronbach's alpha", lambda a, b: _cronbach(_matrix(a, b)))
A(
    "cronbach_alpha_standardized",
    "standardised Cronbach's alpha",
    lambda a, b: _cronbach(_matrix(a, b), standardized=True),
)
A(
    "cronbach_alpha_drop_item_min",
    "lowest alpha after dropping one item",
    lambda a, b: _drop_item(_matrix(a, b), min),
)
A(
    "cronbach_alpha_drop_item_max",
    "highest alpha after dropping one item",
    lambda a, b: _drop_item(_matrix(a, b), max),
)
A(
    "cronbach_alpha_drop_item_mean",
    "mean alpha after dropping one item",
    lambda a, b: _drop_item(_matrix(a, b), np.mean),
)
A(
    "spearman_brown",
    "Spearman-Brown split-half reliability",
    lambda a, b: _spearman_brown(_matrix(a, b)),
)
A(
    "guttman_split_half",
    "Guttman lambda-4 split-half reliability",
    lambda a, b: _guttman(_matrix(a, b)),
)
A(
    "kr20",
    "Kuder-Richardson 20",
    lambda a, b: _kr20(_matrix(a, b)),
    kind="binary_ratings",
)
A(
    "kr21",
    "Kuder-Richardson 21",
    lambda a, b: _kr21(_matrix(a, b)),
    kind="binary_ratings",
)
A("mcdonald_omega", "McDonald's omega total", lambda a, b: _omega(_matrix(a, b)))
A(
    "average_inter_item_correlation",
    "mean correlation between items",
    lambda a, b: _mean_inter_item(_matrix(a, b)),
)
A(
    "mean_item_total_correlation",
    "mean item-total correlation",
    lambda a, b: _item_total(_matrix(a, b), rest=False),
)
A(
    "mean_item_rest_correlation",
    "mean item-rest correlation",
    lambda a, b: _item_total(_matrix(a, b), rest=True),
)
A("standard_error_of_measurement", "SEM from alpha and total SD", lambda a, b: _sem(_matrix(a, b)))
A(
    "relative_standard_error_of_measurement",
    "SEM divided by total SD",
    lambda a, b: _sem(_matrix(a, b), relative=True),
)
A(
    "minimal_detectable_change_95",
    "95% minimal detectable change",
    lambda a, b: 1.959963984540054 * math.sqrt(2) * _sem(_matrix(a, b)),
)
A(
    "test_retest_correlation",
    "correlation between first and second half totals",
    lambda a, b: _split_correlation(_matrix(a, b), "halves"),
)
A(
    "parallel_forms_correlation",
    "correlation between odd and even item totals",
    lambda a, b: _split_correlation(_matrix(a, b), "odd_even"),
)
A(
    "coefficient_of_stability",
    "correlation of repeated half scores",
    lambda a, b: _split_correlation(_matrix(a, b), "halves"),
)
A(
    "coefficient_of_equivalence",
    "correlation of parallel half scores",
    lambda a, b: _split_correlation(_matrix(a, b), "odd_even"),
)
A(
    "coefficient_of_internal_consistency",
    "Cronbach alpha as internal consistency",
    lambda a, b: _cronbach(_matrix(a, b)),
)
A(
    "split_half_odd_even",
    "Spearman-Brown reliability of odd/even halves",
    lambda a, b: _split_reliability(_matrix(a, b), "odd_even"),
)
A(
    "split_half_first_last",
    "Spearman-Brown reliability of first/last halves",
    lambda a, b: _split_reliability(_matrix(a, b), "halves"),
)
A(
    "mean_item_variance",
    "mean variance of item scores",
    lambda a, b: float(np.mean(np.var(_matrix(a, b), axis=0, ddof=1))),
)
A("total_score_variance", "variance of total scores", lambda a, b: _total_variance(_matrix(a, b)))
A(
    "person_variance",
    "variance of person means",
    lambda a, b: float(np.var(np.mean(_matrix(a, b), axis=1), ddof=1)),
)
A(
    "error_variance",
    # The implementation is the classical residual variance, sigma^2 (1 - alpha).
    # The old label described total variance minus item variance, which is twice
    # the sum of the item covariances and not what the number is.
    "total variance times one minus alpha",
    lambda a, b: _error_variance(_matrix(a, b)),
)
A(
    "signal_to_noise_ratio",
    "true variance divided by error variance",
    lambda a, b: _signal_noise(_matrix(a, b)),
)
A(
    "reliability_index",
    "square root of reliability",
    lambda a, b: math.sqrt(max(_cronbach(_matrix(a, b)), 0.0)),
)
A(
    "person_separation_index",
    "true SD divided by error SD",
    lambda a, b: _separation(_matrix(a, b), persons=True),
)
A(
    "person_separation_reliability",
    "person separation reliability",
    lambda a, b: _separation_reliability(_matrix(a, b), persons=True),
)
A(
    "item_separation_index",
    "item SD divided by error SD",
    lambda a, b: _separation(_matrix(a, b), persons=False),
)
A(
    "item_separation_reliability",
    "item separation reliability",
    lambda a, b: _separation_reliability(_matrix(a, b), persons=False),
)
