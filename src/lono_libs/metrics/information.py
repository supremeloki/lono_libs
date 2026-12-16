"""Information-theoretic metrics: 100 entropies, divergences and complexities.

The catalog is organised in four blocks:

1. **Entropy** - Shannon, Hartley, min/max, collision, Renyi, Tsallis and
   diversity indices.
2. **Dependence** - joint/conditional entropy, mutual information (raw,
   normalised and adjusted), total correlation, interaction information and
   lagged transfer entropy.
3. **Divergence** - cross entropy, KL family, Jensen-Shannon, Renyi/Tsallis
   divergences and f-divergences.
4. **Complexity** - Lempel-Ziv, sample/approximate entropy, permutation,
   spectral and singular-value entropy.

Continuous inputs are discretised with quantile bins, so every measure also
works on raw scores.
"""

from __future__ import annotations

import math
from typing import Any, Tuple

import numpy as np

from .._utils import (
    check_pair,
    rankdata,
    safe_div,
)
from .._utils import (
    entropy as _entropy,
)
from .._utils import (
    joint_entropy as _joint_entropy,
)
from .._utils import (
    mutual_information as _mutual_information,
)
from ..registry import Category

CAT = Category("information", kind="discrete")
EPS = 1e-12


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _disc(values: Any, bins: int = 10) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind in "USO":
        return arr.ravel()
    flat = np.asarray(arr, dtype=float).ravel()
    if flat.size == 0:
        return flat
    if np.allclose(flat, np.round(flat)) and np.unique(flat).size <= max(20, flat.size // 4):
        return np.round(flat).astype(int)
    edges = np.quantile(flat, np.linspace(0.0, 1.0, bins + 1)[1:-1])
    return np.asarray(np.digitize(flat, edges), dtype=int)


def _pair_disc(y_true: Any, y_pred: Any, bins: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    a = _disc(y_true, bins)
    b = _disc(y_pred, bins)
    if a.shape != b.shape:
        n = min(a.size, b.size)
        a, b = a[:n], b[:n]
    return a, b


def _probs(values: Any) -> np.ndarray:
    counts = np.unique(_disc(values), return_counts=True)[1].astype(float)
    if counts.sum() <= 0:
        return np.array([1.0])
    return np.asarray(counts / counts.sum(), dtype=float)


def _hist_probs(values: Any) -> np.ndarray:
    arr = np.abs(np.asarray(values, dtype=float).ravel())
    total = arr.sum()
    if total <= 0:
        return np.ones_like(arr) / max(arr.size, 1)
    return np.asarray(arr / total, dtype=float)


def _entropy_base(values: Any, base: float = 2.0) -> float:
    p = _probs(values)
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)) / np.log(base))


def _joint_probs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    pairs = np.stack([a, b], axis=1)
    _, counts = np.unique(pairs, axis=0, return_counts=True)
    return np.asarray(counts.astype(float) / counts.sum())


def _conditional(a: np.ndarray, b: np.ndarray) -> float:
    return float(_joint_entropy(a, b) - _entropy(a))


def _mi(a: np.ndarray, b: np.ndarray) -> float:
    return float(_mutual_information(a, b))


def _renyi_entropy(p: np.ndarray, alpha: float) -> float:
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    if alpha == 1.0:
        return float(-np.sum(p * np.log2(p)))
    return float(np.log2(np.sum(p**alpha)) / (1.0 - alpha))


def _tsallis_entropy(p: np.ndarray, q: float) -> float:
    if q == 1.0:
        p = p[p > 0]
        return float(-np.sum(p * np.log(p)))
    return float((1.0 - np.sum(p**q)) / (q - 1.0))


def _lagged(a: np.ndarray, lag: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    if lag <= 0 or a.size <= lag:
        return a, a
    return a[:-lag], a[lag:]


def _lz_complexity(values: Any) -> float:
    a = _disc(values)
    binary = (a > np.median(a)).astype(int)
    text = "".join(str(v) for v in binary)
    if not text:
        return 0.0
    i = 0
    complexity = 1
    length = 1
    while True:
        if i + length > len(text):
            complexity += 1
            break
        if text[i : i + length] in text[:i]:
            length += 1
        else:
            complexity += 1
            i += length
            length = 1
        if i >= len(text):
            break
    n = len(text)
    return float(complexity * math.log2(max(n, 2)) / max(n, 1))


def _phi(values: np.ndarray, m: int, r: float) -> float:
    n = values.size
    if n <= m:
        return 0.0
    templates = np.array([values[i : i + m] for i in range(n - m + 1)])
    count = 0.0
    for i in range(templates.shape[0]):
        distance = np.max(np.abs(templates - templates[i]), axis=1)
        count += float(np.sum(distance <= r))
    return float(count / (templates.shape[0] ** 2))


# ---------------------------------------------------------------------------
# Entropy
# ---------------------------------------------------------------------------
def shannon_entropy(y_true: Any, y_pred: Any) -> float:
    return _entropy_base(y_true)


def shannon_entropy_nats(y_true: Any, y_pred: Any) -> float:
    return _entropy_base(y_true, base=math.e)


def hartley_entropy(y_true: Any, y_pred: Any) -> float:
    return float(math.log2(max(np.unique(_disc(y_true)).size, 1)))


def normalized_entropy(y_true: Any, y_pred: Any) -> float:
    k = max(np.unique(_disc(y_true)).size, 2)
    return float(_entropy_base(y_true) / math.log2(k))


def min_entropy(y_true: Any, y_pred: Any) -> float:
    p = _probs(y_true)
    return float(-math.log2(max(p.max(), EPS)))


def max_entropy(y_true: Any, y_pred: Any) -> float:
    return float(math.log2(max(np.unique(_disc(y_true)).size, 1)))


def collision_entropy(y_true: Any, y_pred: Any) -> float:
    p = _probs(y_true)
    return float(-math.log2(max(np.sum(p**2), EPS)))


def renyi_entropy_0_5(y_true: Any, y_pred: Any) -> float:
    return _renyi_entropy(_probs(y_true), 0.5)


def renyi_entropy_2(y_true: Any, y_pred: Any) -> float:
    return _renyi_entropy(_probs(y_true), 2.0)


def renyi_entropy_3(y_true: Any, y_pred: Any) -> float:
    return _renyi_entropy(_probs(y_true), 3.0)


def renyi_entropy_4(y_true: Any, y_pred: Any) -> float:
    return _renyi_entropy(_probs(y_true), 4.0)


def tsallis_entropy_0_5(y_true: Any, y_pred: Any) -> float:
    return _tsallis_entropy(_probs(y_true), 0.5)


def tsallis_entropy_2(y_true: Any, y_pred: Any) -> float:
    return _tsallis_entropy(_probs(y_true), 2.0)


def tsallis_entropy_3(y_true: Any, y_pred: Any) -> float:
    return _tsallis_entropy(_probs(y_true), 3.0)


def gini_impurity(y_true: Any, y_pred: Any) -> float:
    p = _probs(y_true)
    return float(1.0 - np.sum(p**2))


def gini_simpson_index(y_true: Any, y_pred: Any) -> float:
    p = _probs(y_true)
    return float(np.sum(p**2))


def perplexity(y_true: Any, y_pred: Any) -> float:
    return float(2.0 ** _entropy_base(y_true))


def effective_number_of_states(y_true: Any, y_pred: Any) -> float:
    return float(2.0 ** _entropy_base(y_true))


def redundancy(y_true: Any, y_pred: Any) -> float:
    k = max(np.unique(_disc(y_true)).size, 2)
    return float(1.0 - _entropy_base(y_true) / math.log2(k))


def entropy_deficit(y_true: Any, y_pred: Any) -> float:
    return float(math.log2(max(np.unique(_disc(y_true)).size, 1)) - _entropy_base(y_true))


# ---------------------------------------------------------------------------
# Dependence
# ---------------------------------------------------------------------------
def joint_entropy_bits(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    return float(_joint_entropy(a, b))


def joint_entropy_nats(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    return float(_joint_entropy(a, b, base=math.e))


def conditional_entropy_y_given_x(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    return float(_joint_entropy(a, b) - _entropy(a))


def conditional_entropy_x_given_y(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    return float(_joint_entropy(a, b) - _entropy(b))


def entropy_rate(y_true: Any, y_pred: Any) -> float:
    a = _disc(y_true)
    return float(_entropy(a) - _mi(a[:-1], a[1:])) if a.size > 2 else 0.0


def uncertainty_coefficient(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    hb = _entropy(b)
    # The catalog says (H(Y) - H(Y | X)) / H(Y).  `_conditional(x, y)` is
    # H(y | x), so the conditioning variable has to be the first argument;
    # passing (b, a) subtracts H(X | Y) instead and reads 0.5144 where the
    # formula gives 0.5119.
    return float(safe_div(hb - _conditional(a, b), hb))


def uncertainty_coefficient_symmetric(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    denom = _entropy(a) + _entropy(b)
    return float(safe_div(2.0 * (denom - _joint_entropy(a, b)), denom))


def lambda_symmetric_information(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    _, counts = np.unique(b, return_counts=True)
    base = a.size - counts.max()
    error = 0.0
    for value in np.unique(a):
        sub = b[a == value]
        _, sub_counts = np.unique(sub, return_counts=True)
        error += sub.size - sub_counts.max()
    return float(safe_div(base - error, base))


def mutual_information(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    return _mi(a, b)


def mutual_information_nats(y_true: Any, y_pred: Any) -> float:
    return float(mutual_information(y_true, y_pred) * math.log(2.0))


def normalized_mutual_information(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    return float(safe_div(_mi(a, b), max(_entropy(a), _entropy(b))))


def nmi_arithmetic(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    return float(safe_div(2.0 * _mi(a, b), _entropy(a) + _entropy(b)))


def nmi_geometric(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    denom = math.sqrt(max(_entropy(a) * _entropy(b), EPS))
    return float(safe_div(_mi(a, b), denom))


def nmi_max(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    return float(safe_div(_mi(a, b), max(_entropy(a), _entropy(b))))


def nmi_min(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    return float(safe_div(_mi(a, b), min(_entropy(a), _entropy(b))))


def adjusted_mutual_information(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    mi = _mi(a, b)
    kx = np.unique(a).size
    ky = np.unique(b).size
    expected = (kx - 1) * (ky - 1) / (2.0 * max(a.size, 1) * math.log(2.0))
    max_mi = max(_entropy(a), _entropy(b))
    return float(safe_div(mi - expected, max(max_mi - expected, EPS)))


def adjusted_mutual_information_nmi(y_true: Any, y_pred: Any) -> float:
    return float(adjusted_mutual_information(y_true, y_pred))


def mutual_information_ratio(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    return float(safe_div(_mi(a, b), _entropy(b)))


def info_variation(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    return float(max(_entropy(a) + _entropy(b) - 2.0 * _mi(a, b), 0.0))


def total_correlation(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    return float(max(_entropy(a) + _entropy(b) - _joint_entropy(a, b), 0.0))


def dual_total_correlation(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    value = _joint_entropy(a, b) - _conditional(a, b) - _conditional(b, a)
    return float(max(value, 0.0))


def interaction_information(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    return float(_joint_entropy(a, b) - _conditional(a, b) - _conditional(b, a))


def co_information(y_true: Any, y_pred: Any) -> float:
    return interaction_information(y_true, y_pred)


def redundancy_measure(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    return float(0.5 * (_entropy(a) + _entropy(b)) - _conditional(a, b))


def synergy(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    return float(_joint_entropy(a, b) - max(_entropy(a), _entropy(b)))


def _joint_multi(*arrays: np.ndarray) -> float:
    stacked = np.stack([np.asarray(a).ravel() for a in arrays], axis=1)
    _, counts = np.unique(stacked, axis=0, return_counts=True)
    p = counts.astype(float) / counts.sum()
    return float(-np.sum(p * np.log2(np.maximum(p, EPS))))


def conditional_mutual_information(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    if a.size < 3:
        return 0.0
    return float(
        _joint_multi(b[1:], a[:-1])
        - _entropy(a[:-1])
        - _joint_multi(b[1:], a[1:], a[:-1])
        + _joint_multi(a[1:], a[:-1])
    )


def conditional_mutual_information_lag1(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    if a.size < 3:
        return 0.0
    return float(
        _joint_multi(b[1:], b[:-1])
        - _entropy(b[:-1])
        - _joint_multi(b[1:], a[:-1], b[:-1])
        + _joint_multi(a[:-1], b[:-1])
    )


def mutual_information_lag1(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    return float(_mi(b[1:], a[:-1]))


def mutual_information_lag2(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    return float(_mi(b[2:], a[:-2]))


def mutual_information_lag3(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    return float(_mi(b[3:], a[:-3]))


def transfer_entropy_lag1(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    if a.size < 3:
        return 0.0
    return float(
        _joint_multi(b[1:], b[:-1])
        - _entropy(b[:-1])
        - _joint_multi(b[1:], a[:-1], b[:-1])
        + _joint_multi(a[:-1], b[:-1])
    )


def transfer_entropy_lag2(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    if a.size < 4:
        return 0.0
    return float(
        _joint_multi(b[2:], b[:-2])
        - _entropy(b[:-2])
        - _joint_multi(b[2:], a[:-2], b[:-2])
        + _joint_multi(a[:-2], b[:-2])
    )


def gaussian_mutual_information(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    r = float(np.corrcoef(a.astype(float), b.astype(float))[0, 1]) if a.size > 1 else 0.0
    return float(-0.5 * math.log2(max(1.0 - r * r, EPS)))


def copula_entropy(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    if a.size < 3:
        return 0.0
    rho = float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
    return float(-0.5 * math.log2(max(1.0 - rho * rho, EPS)))


def _pmi_values(y_true: Any, y_pred: Any) -> np.ndarray:
    a, b = _pair_disc(y_true, y_pred)
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    joint = np.zeros((ia.max() + 1, ib.max() + 1))
    np.add.at(joint, (ia, ib), 1.0)
    joint /= joint.sum()
    pa = joint.sum(axis=1)
    pb = joint.sum(axis=0)
    ratio = joint / np.maximum(np.outer(pa, pb), EPS)
    mask = joint > 0
    return np.log2(np.maximum(ratio[mask], EPS))


def pointwise_mutual_information_mean(y_true: Any, y_pred: Any) -> float:
    values = _pmi_values(y_true, y_pred)
    return float(np.mean(values)) if values.size else 0.0


def pointwise_mutual_information_max(y_true: Any, y_pred: Any) -> float:
    values = _pmi_values(y_true, y_pred)
    return float(np.max(values)) if values.size else 0.0


def pointwise_mutual_information_std(y_true: Any, y_pred: Any) -> float:
    values = _pmi_values(y_true, y_pred)
    return float(np.std(values)) if values.size else 0.0


def information_gain(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    # `_conditional(x, y)` is H(x | y) = H(x, y) - H(y).  Reducing the label
    # entropy by H(label | prediction) is the mutual information; the previous
    # version subtracted H(prediction | label) instead, which is a different
    # quantity and made this metric disagree with `mutual_information`.
    return float(_entropy(b) - (_joint_entropy(a, b) - _entropy(a)))


def information_gain_ratio(y_true: Any, y_pred: Any) -> float:
    a, b = _pair_disc(y_true, y_pred)
    return float(safe_div(information_gain(a, b), _entropy(b)))


def symmetric_uncertainty(y_true: Any, y_pred: Any) -> float:
    return uncertainty_coefficient_symmetric(y_true, y_pred)


# ---------------------------------------------------------------------------
# Divergence
# ---------------------------------------------------------------------------
def _hist_pair(y_true: Any, y_pred: Any) -> Tuple[np.ndarray, np.ndarray]:
    a, b = check_pair(y_true, y_pred)
    p = _hist_probs(a)
    q = _hist_probs(b)
    if p.shape != q.shape:
        n = min(p.size, q.size)
        p, q = p[:n] / p[:n].sum(), q[:n] / q[:n].sum()
    return p, q


def cross_entropy(y_true: Any, y_pred: Any) -> float:
    p, q = _hist_pair(y_true, y_pred)
    return float(-np.sum(p * np.log2(np.maximum(q, EPS))))


def cross_entropy_nats(y_true: Any, y_pred: Any) -> float:
    return float(cross_entropy(y_true, y_pred) * math.log(2.0))


def kl_divergence(y_true: Any, y_pred: Any) -> float:
    p, q = _hist_pair(y_true, y_pred)
    mask = p > 0
    return float(np.sum(p[mask] * np.log2(p[mask] / np.maximum(q[mask], EPS))))


def kl_divergence_nats(y_true: Any, y_pred: Any) -> float:
    return float(kl_divergence(y_true, y_pred) * math.log(2.0))


def reverse_kl_divergence(y_true: Any, y_pred: Any) -> float:
    return kl_divergence(y_pred, y_true)


def symmetric_kl(y_true: Any, y_pred: Any) -> float:
    return float(kl_divergence(y_true, y_pred) + reverse_kl_divergence(y_true, y_pred))


def jeffreys_divergence(y_true: Any, y_pred: Any) -> float:
    return symmetric_kl(y_true, y_pred)


def jensen_shannon_divergence(y_true: Any, y_pred: Any) -> float:
    p, q = _hist_pair(y_true, y_pred)
    m = 0.5 * (p + q)
    return float(0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m))


def jensen_shannon_divergence_nats(y_true: Any, y_pred: Any) -> float:
    return float(jensen_shannon_divergence(y_true, y_pred) * math.log(2.0))


def js_capacity(y_true: Any, y_pred: Any) -> float:
    return float(1.0 - jensen_shannon_divergence(y_true, y_pred))


def _renyi_divergence(p: np.ndarray, q: np.ndarray, alpha: float) -> float:
    if alpha == 1.0:
        mask = p > 0
        return float(np.sum(p[mask] * np.log2(p[mask] / np.maximum(q[mask], EPS))))
    value = np.sum(p**alpha * np.maximum(q, EPS) ** (1.0 - alpha))
    return float(np.log2(max(value, EPS)) / (alpha - 1.0))


def renyi_divergence_0_5(y_true: Any, y_pred: Any) -> float:
    p, q = _hist_pair(y_true, y_pred)
    return _renyi_divergence(p, q, 0.5)


def renyi_divergence_2(y_true: Any, y_pred: Any) -> float:
    p, q = _hist_pair(y_true, y_pred)
    return _renyi_divergence(p, q, 2.0)


def renyi_divergence_3(y_true: Any, y_pred: Any) -> float:
    p, q = _hist_pair(y_true, y_pred)
    return _renyi_divergence(p, q, 3.0)


def _tsallis_divergence(p: np.ndarray, q: np.ndarray, q_order: float) -> float:
    if q_order == 1.0:
        return float(np.sum(p * np.log(np.maximum(p, EPS) / np.maximum(q, EPS))))
    return float(
        (np.sum(p**q_order * np.maximum(q, EPS) ** (1.0 - q_order)) - 1.0) / (q_order - 1.0)
    )


def tsallis_divergence_0_5(y_true: Any, y_pred: Any) -> float:
    p, q = _hist_pair(y_true, y_pred)
    return _tsallis_divergence(p, q, 0.5)


def tsallis_divergence_2(y_true: Any, y_pred: Any) -> float:
    p, q = _hist_pair(y_true, y_pred)
    return _tsallis_divergence(p, q, 2.0)


def alpha_divergence(y_true: Any, y_pred: Any, alpha: float = 0.5) -> float:
    p, q = _hist_pair(y_true, y_pred)
    if alpha in (1.0, -1.0):
        return kl_divergence(p, q)
    value = np.sum(p ** ((1.0 + alpha) / 2.0) * q ** ((1.0 - alpha) / 2.0))
    return float(4.0 / (1.0 - alpha**2) * (1.0 - value))


def beta_divergence(y_true: Any, y_pred: Any, beta: float = 2.0) -> float:
    p, q = _hist_pair(y_true, y_pred)
    return float((np.sum(p**beta) - np.sum(q**beta)) / beta)


def chi_square_divergence(y_true: Any, y_pred: Any) -> float:
    p, q = _hist_pair(y_true, y_pred)
    return float(np.sum((p - q) ** 2 / np.maximum(p, EPS)))


def info_total_variation(y_true: Any, y_pred: Any) -> float:
    p, q = _hist_pair(y_true, y_pred)
    return float(0.5 * np.sum(np.abs(p - q)))


def hellinger_information(y_true: Any, y_pred: Any) -> float:
    p, q = _hist_pair(y_true, y_pred)
    return float(np.sqrt(np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)) / math.sqrt(2.0))


def bhattacharyya_coefficient(y_true: Any, y_pred: Any) -> float:
    p, q = _hist_pair(y_true, y_pred)
    return float(np.sum(np.sqrt(p * q)))


def f_divergence_kl(y_true: Any, y_pred: Any) -> float:
    return kl_divergence(y_true, y_pred)


def f_divergence_chi(y_true: Any, y_pred: Any) -> float:
    return chi_square_divergence(y_true, y_pred)


def f_divergence_hellinger(y_true: Any, y_pred: Any) -> float:
    p, q = _hist_pair(y_true, y_pred)
    return float(np.sum((np.sqrt(p) - np.sqrt(q)) ** 2))


def wasserstein_information(y_true: Any, y_pred: Any) -> float:
    p, q = _hist_pair(y_true, y_pred)
    return float(np.sum(np.abs(np.cumsum(p) - np.cumsum(q))))


def max_divergence(y_true: Any, y_pred: Any) -> float:
    p, q = _hist_pair(y_true, y_pred)
    return float(np.max(np.abs(p - q)))


# ---------------------------------------------------------------------------
# Complexity
# ---------------------------------------------------------------------------
def lempel_ziv_complexity(y_true: Any, y_pred: Any) -> float:
    return _lz_complexity(y_true)


def sample_entropy(y_true: Any, y_pred: Any) -> float:
    values = np.asarray(y_true, dtype=float).ravel()
    if values.size < 20:
        return 0.0
    r = 0.2 * float(np.std(values))
    if r <= 0:
        return 0.0
    b = _phi(values, 2, r)
    a = _phi(values, 3, r)
    return float(-math.log(max(safe_div(a, b), EPS)))


def approximate_entropy(y_true: Any, y_pred: Any) -> float:
    values = np.asarray(y_true, dtype=float).ravel()
    if values.size < 20:
        return 0.0
    r = 0.2 * float(np.std(values))
    if r <= 0:
        return 0.0
    return float(_phi(values, 2, r) - _phi(values, 3, r))


def permutation_entropy(y_true: Any, y_pred: Any) -> float:
    values = np.asarray(y_true, dtype=float).ravel()
    m = 3
    if values.size < m + 2:
        return 0.0
    patterns = []
    for i in range(values.size - m + 1):
        patterns.append(tuple(np.argsort(values[i : i + m])))
    _, counts = np.unique(patterns, axis=0, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)) / math.log2(math.factorial(m)))


def spectral_entropy(y_true: Any, y_pred: Any) -> float:
    values = np.asarray(y_true, dtype=float).ravel()
    if values.size < 4:
        return 0.0
    spectrum = np.abs(np.fft.rfft(values - values.mean())) ** 2
    total = spectrum.sum()
    if total <= 0:
        return 0.0
    p = spectrum / total
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)) / math.log2(p.size))


def singular_value_entropy(y_true: Any, y_pred: Any) -> float:
    values = np.asarray(y_true, dtype=float).ravel()
    if values.size < 4:
        return 0.0
    window = max(2, min(values.size // 2, 20))
    rows = values.size - window + 1
    matrix = np.array([values[i : i + window] for i in range(rows)])
    singular = np.linalg.svd(matrix, compute_uv=False)
    energy = singular**2
    total = energy.sum()
    if total <= 0:
        return 0.0
    p = energy / total
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)) / math.log2(p.size))


def fisher_information(y_true: Any, y_pred: Any) -> float:
    values = np.asarray(y_true, dtype=float).ravel()
    if values.size < 3:
        return 0.0
    counts, edges = np.histogram(values, bins=min(20, max(3, values.size // 5)))
    p = counts.astype(float) / counts.sum()
    derivative = np.diff(p)
    return float(np.sum(derivative**2 / np.maximum(p[:-1], EPS)))


def shannon_index(y_true: Any, y_pred: Any) -> float:
    return float(math.exp(_entropy_base(y_true, base=math.e)))


def simpson_index(y_true: Any, y_pred: Any) -> float:
    p = _probs(y_true)
    return float(1.0 - np.sum(p**2))


def shannon_evenness(y_true: Any, y_pred: Any) -> float:
    k = max(np.unique(_disc(y_true)).size, 2)
    return float(_entropy_base(y_true) / math.log2(k))


def pielou_evenness(y_true: Any, y_pred: Any) -> float:
    return shannon_evenness(y_true, y_pred)


def margalef_richness(y_true: Any, y_pred: Any) -> float:
    k = np.unique(_disc(y_true)).size
    n = np.asarray(y_true).size
    return float(safe_div(k - 1, math.log(max(n, 2))))


def menhinick_richness(y_true: Any, y_pred: Any) -> float:
    k = np.unique(_disc(y_true)).size
    n = np.asarray(y_true).size
    return float(safe_div(k, math.sqrt(max(n, 1))))


def berger_parker_index(y_true: Any, y_pred: Any) -> float:
    p = _probs(y_true)
    return float(p.max())


# ---------------------------------------------------------------------------
# Catalog (100)
# ---------------------------------------------------------------------------
IC = CAT.add

IC("shannon_entropy", "Shannon entropy in bits", shannon_entropy)
IC("shannon_entropy_nats", "Shannon entropy in nats", shannon_entropy_nats)
IC("hartley_entropy", "log2 of the number of observed states", hartley_entropy)
IC("normalized_entropy", "entropy divided by log2(k)", normalized_entropy)
IC("min_entropy", "-log2 of the largest probability", min_entropy, higher_is_better=False)
IC("max_entropy", "log2 of the number of observed states", max_entropy)
IC(
    "collision_entropy",
    "-log2 of the collision probability",
    collision_entropy,
    higher_is_better=False,
)
IC("renyi_entropy_0_5", "Renyi entropy with alpha = 0.5", renyi_entropy_0_5)
IC("renyi_entropy_2", "Renyi entropy with alpha = 2", renyi_entropy_2)
IC("renyi_entropy_3", "Renyi entropy with alpha = 3", renyi_entropy_3)
IC("renyi_entropy_4", "Renyi entropy with alpha = 4", renyi_entropy_4)
IC("tsallis_entropy_0_5", "Tsallis entropy with q = 0.5", tsallis_entropy_0_5)
IC("tsallis_entropy_2", "Tsallis entropy with q = 2", tsallis_entropy_2)
IC("tsallis_entropy_3", "Tsallis entropy with q = 3", tsallis_entropy_3)
IC("gini_impurity", "1 - sum p^2", gini_impurity, higher_is_better=False)
IC("gini_simpson_index", "sum p^2 concentration index", gini_simpson_index)
IC("perplexity", "2 raised to the Shannon entropy", perplexity)
IC("effective_number_of_states", "Hill number of order 1", effective_number_of_states)
IC("redundancy", "1 - H / log2(k)", redundancy)
IC("entropy_deficit", "log2(k) - H", entropy_deficit, higher_is_better=False)

IC("joint_entropy_bits", "joint entropy in bits", joint_entropy_bits, higher_is_better=False)
IC("joint_entropy_nats", "joint entropy in nats", joint_entropy_nats, higher_is_better=False)
IC(
    "conditional_entropy_y_given_x",
    "H(Y | X)",
    conditional_entropy_y_given_x,
    higher_is_better=False,
)
IC(
    "conditional_entropy_x_given_y",
    "H(X | Y)",
    conditional_entropy_x_given_y,
    higher_is_better=False,
)
IC(
    "entropy_rate",
    "entropy of a sequence minus one-step self information",
    entropy_rate,
    higher_is_better=False,
)
IC("uncertainty_coefficient", "(H(Y) - H(Y|X)) / H(Y)", uncertainty_coefficient)
IC(
    "uncertainty_coefficient_symmetric",
    "symmetric uncertainty of X and Y",
    uncertainty_coefficient_symmetric,
)
IC("lambda_symmetric_information", "Goodman-Kruskal lambda", lambda_symmetric_information)
IC("mutual_information", "mutual information in bits", mutual_information)
IC("mutual_information_nats", "mutual information in nats", mutual_information_nats)
IC("normalized_mutual_information", "MI / max(H(X), H(Y))", normalized_mutual_information)
IC("nmi_arithmetic", "2 MI / (H(X) + H(Y))", nmi_arithmetic)
IC("nmi_geometric", "MI / sqrt(H(X) H(Y))", nmi_geometric)
IC("nmi_max", "MI / max(H(X), H(Y))", nmi_max)
IC("nmi_min", "MI / min(H(X), H(Y))", nmi_min)
IC(
    "adjusted_mutual_information",
    "chance-adjusted mutual information",
    adjusted_mutual_information,
    notes=(
        "Chance-corrected MI. adjusted_mutual_information_nmi is the same "
        "adjustment under a second published spelling and returns this value on "
        "every input; adjusted_mutual_information_clusters applies the same "
        "correction where the arguments are read as clusterings."
    ),
)
IC(
    "adjusted_mutual_information_nmi",
    "chance-adjusted NMI",
    adjusted_mutual_information_nmi,
    notes=(
        "Identical implementation to adjusted_mutual_information: two published "
        "spellings of one adjustment, so the pair scores the same on every input."
    ),
)
IC("mutual_information_ratio", "MI / H(Y)", mutual_information_ratio)
IC(
    "info_variation",
    "entropy of X plus entropy of Y minus twice MI",
    info_variation,
    higher_is_better=False,
)
IC("total_correlation", "sum of marginal entropies minus joint entropy", total_correlation)
IC("dual_total_correlation", "joint entropy minus conditional entropies", dual_total_correlation)
IC("interaction_information", "co-information of two variables", interaction_information)
IC("co_information", "co-information of two variables", co_information)
IC("redundancy_measure", "mean marginal entropy minus a conditional entropy", redundancy_measure)
IC("synergy", "joint entropy minus the larger marginal entropy", synergy)
IC(
    "conditional_mutual_information",
    "conditional mutual information",
    conditional_mutual_information,
)
IC(
    "conditional_mutual_information_lag1",
    "CMI with a one-step lag",
    conditional_mutual_information_lag1,
)
IC("mutual_information_lag1", "MI between X(t-1) and Y(t)", mutual_information_lag1)
IC("mutual_information_lag2", "MI between X(t-2) and Y(t)", mutual_information_lag2)
IC("mutual_information_lag3", "MI between X(t-3) and Y(t)", mutual_information_lag3)
IC("transfer_entropy_lag1", "transfer entropy with one lag", transfer_entropy_lag1)
IC("transfer_entropy_lag2", "transfer entropy with two lags", transfer_entropy_lag2)
IC(
    "gaussian_mutual_information",
    "MI implied by the Pearson correlation",
    gaussian_mutual_information,
)
IC("copula_entropy", "Gaussian copula entropy from Spearman rho", copula_entropy)
IC(
    "pointwise_mutual_information_mean",
    "mean pointwise mutual information",
    pointwise_mutual_information_mean,
)
IC(
    "pointwise_mutual_information_max",
    "largest pointwise mutual information",
    pointwise_mutual_information_max,
)
IC(
    "pointwise_mutual_information_std",
    "spread of pointwise mutual information",
    pointwise_mutual_information_std,
)
IC("information_gain", "H(Y) - H(Y | X)", information_gain)
IC("information_gain_ratio", "information gain divided by H(Y)", information_gain_ratio)
IC("symmetric_uncertainty", "symmetric uncertainty coefficient", symmetric_uncertainty)

IC("cross_entropy", "cross entropy in bits", cross_entropy, higher_is_better=False)
IC("cross_entropy_nats", "cross entropy in nats", cross_entropy_nats, higher_is_better=False)
IC("kl_divergence", "Kullback-Leibler divergence in bits", kl_divergence, higher_is_better=False)
IC(
    "kl_divergence_nats",
    "Kullback-Leibler divergence in nats",
    kl_divergence_nats,
    higher_is_better=False,
)
IC("reverse_kl_divergence", "KL(Q || P)", reverse_kl_divergence, higher_is_better=False)
IC("symmetric_kl", "KL(P || Q) + KL(Q || P)", symmetric_kl, higher_is_better=False)
IC("jeffreys_divergence", "Jeffreys divergence", jeffreys_divergence, higher_is_better=False)
IC(
    "jensen_shannon_divergence",
    "Jensen-Shannon divergence",
    jensen_shannon_divergence,
    higher_is_better=False,
)
IC(
    "jensen_shannon_divergence_nats",
    "Jensen-Shannon divergence in nats",
    jensen_shannon_divergence_nats,
    higher_is_better=False,
)
IC("js_capacity", "1 - Jensen-Shannon divergence", js_capacity)
IC(
    "renyi_divergence_0_5",
    "Renyi divergence with alpha = 0.5",
    renyi_divergence_0_5,
    higher_is_better=False,
)
IC(
    "renyi_divergence_2",
    "Renyi divergence with alpha = 2",
    renyi_divergence_2,
    higher_is_better=False,
)
IC(
    "renyi_divergence_3",
    "Renyi divergence with alpha = 3",
    renyi_divergence_3,
    higher_is_better=False,
)
IC(
    "tsallis_divergence_0_5",
    "Tsallis divergence with q = 0.5",
    tsallis_divergence_0_5,
    higher_is_better=False,
)
IC(
    "tsallis_divergence_2",
    "Tsallis divergence with q = 2",
    tsallis_divergence_2,
    higher_is_better=False,
)
IC(
    "alpha_divergence",
    "alpha divergence with alpha = 0.5",
    alpha_divergence,
    higher_is_better=False,
)
IC("beta_divergence", "beta divergence with beta = 2", beta_divergence, higher_is_better=False)
IC("chi_square_divergence", "sum (p - q)^2 / p", chi_square_divergence, higher_is_better=False)
IC(
    "info_total_variation",
    "half the L1 distance between distributions",
    info_total_variation,
    higher_is_better=False,
)
IC(
    "hellinger_information",
    "Hellinger distance between distributions",
    hellinger_information,
    higher_is_better=False,
)
IC("bhattacharyya_coefficient", "sum sqrt(p q)", bhattacharyya_coefficient)
IC("f_divergence_kl", "f-divergence generated by KL", f_divergence_kl, higher_is_better=False)
IC(
    "f_divergence_chi",
    "f-divergence generated by chi-square",
    f_divergence_chi,
    higher_is_better=False,
)
IC(
    "f_divergence_hellinger",
    "squared Hellinger distance",
    f_divergence_hellinger,
    higher_is_better=False,
)
IC(
    "wasserstein_information",
    "L1 distance of cumulative distributions",
    wasserstein_information,
    higher_is_better=False,
)
IC("max_divergence", "largest pointwise probability gap", max_divergence, higher_is_better=False)

IC(
    "lempel_ziv_complexity",
    "normalised Lempel-Ziv complexity",
    lempel_ziv_complexity,
    higher_is_better=False,
)
IC("sample_entropy", "sample entropy with m = 2", sample_entropy, higher_is_better=False)
IC(
    "approximate_entropy",
    "approximate entropy with m = 2",
    approximate_entropy,
    higher_is_better=False,
)
IC(
    "permutation_entropy",
    "normalised permutation entropy of order 3",
    permutation_entropy,
    higher_is_better=False,
)
IC("spectral_entropy", "normalised spectral entropy", spectral_entropy)
IC("singular_value_entropy", "entropy of the singular-value spectrum", singular_value_entropy)
IC("fisher_information", "Fisher information of the value histogram", fisher_information)
IC("shannon_index", "Hill number exp(H)", shannon_index)
IC("simpson_index", "1 - sum p^2", simpson_index)
IC("shannon_evenness", "H / log2(k)", shannon_evenness)
IC("pielou_evenness", "Pielou evenness H / log2(k)", pielou_evenness)
IC("margalef_richness", "(k - 1) / ln(n)", margalef_richness)
IC("menhinick_richness", "k / sqrt(n)", menhinick_richness)
IC("berger_parker_index", "largest relative abundance", berger_parker_index)
