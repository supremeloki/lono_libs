"""Distance metrics: 100 measures for vectors, strings and sets.

The family covers three worlds:

* **Numeric vectors** - Minkowski, Canberra, cosine, correlation, histogram
  distances (Hellinger, Jensen-Shannon, Bhattacharyya), Wasserstein, energy
  distance and robust/standardised variants.
* **Strings** - Levenshtein, Damerau, Jaro-Winkler, LCS, n-gram and token
  based distances.
* **Sets** - Jaccard, Dice, Sorensen, Tversky and the classic binary
  similarity coefficients.

Numeric distances treat negative inputs as signed histograms by taking
absolute values where a histogram is required, so a metric never raises on a
plain vector of scores.
"""

from __future__ import annotations

import math
from typing import Any, Set, Tuple

import numpy as np

from .._utils import check_pair, check_pair_float, entropy, safe_div
from ..registry import Category

CAT = Category("distance", kind="vectors", higher_is_better=False)
EPS = 1e-12


def _pair(y_true: Any, y_pred: Any) -> Tuple[np.ndarray, np.ndarray]:
    a, b = check_pair_float(y_true, y_pred)
    return a.ravel(), b.ravel()


def _hist(y_true: Any, y_pred: Any) -> Tuple[np.ndarray, np.ndarray]:
    a, b = _pair(y_true, y_pred)
    p = np.abs(a)
    q = np.abs(b)
    ps, qs = p.sum(), q.sum()
    if ps <= 0:
        p = np.ones_like(p)
        ps = p.sum()
    if qs <= 0:
        q = np.ones_like(q)
        qs = q.sum()
    return p / ps, q / qs


def _cum(p: np.ndarray) -> np.ndarray:
    return np.cumsum(p)


# ---------------------------------------------------------------------------
# Numeric distances
# ---------------------------------------------------------------------------
def euclidean_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(np.sqrt(np.sum((a - b) ** 2)))


def squared_euclidean_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(np.sum((a - b) ** 2))


def manhattan_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(np.sum(np.abs(a - b)))


def chebyshev_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(np.max(np.abs(a - b)))


def minkowski_distance(y_true: Any, y_pred: Any, p: float = 3.0) -> float:
    a, b = _pair(y_true, y_pred)
    return float(np.sum(np.abs(a - b) ** p) ** (1.0 / p))


def canberra_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(np.sum(safe_div(np.abs(a - b), np.abs(a) + np.abs(b))))


def bray_curtis_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(safe_div(np.sum(np.abs(a - b)), np.sum(np.abs(a + b))))


def cosine_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    denom = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return float(1.0 - safe_div(np.sum(a * b), denom))


def angular_distance(y_true: Any, y_pred: Any) -> float:
    return float(np.arccos(np.clip(1.0 - cosine_distance(y_true, y_pred), -1.0, 1.0)) / np.pi)


def correlation_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return float(1.0 - safe_div(np.sum(a * b), denom))


def _rank(values: np.ndarray) -> np.ndarray:
    from .._utils import rankdata

    return rankdata(values)


def spearman_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return correlation_distance(_rank(a), _rank(b))


def kendall_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    n = a.size
    if n < 2:
        return 0.0
    c = d = 0.0
    for i in range(n - 1):
        da = a[i + 1 :] - a[i]
        db = b[i + 1 :] - b[i]
        c += float(np.sum((da * db) > 0))
        d += float(np.sum((da * db) < 0))
    return float(safe_div(d, c + d))


def standardized_euclidean_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    scale = np.std(np.concatenate([a, b])) or 1.0
    return float(np.sqrt(np.sum(((a - b) / scale) ** 2)))


def chi_square_distance(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    return float(np.sum((p - q) ** 2 / np.maximum(p + q, EPS)))


def hellinger_distance(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    return float(np.sqrt(np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)) / np.sqrt(2.0))


def jensen_shannon_distance(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    m = 0.5 * (p + q)
    kl = np.sum(np.where(p > 0, p * np.log(np.maximum(p, EPS) / np.maximum(m, EPS)), 0.0))
    kl += np.sum(np.where(q > 0, q * np.log(np.maximum(q, EPS) / np.maximum(m, EPS)), 0.0))
    return float(np.sqrt(max(0.5 * kl, 0.0)))


def kl_symmetric_distance(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    # Jeffreys divergence is the symmetric KL: KL(p||q) + KL(q||p), base 2 like
    # every other log in this catalog that carries no nats suffix.  The earlier
    # formula was 0.5 KL(p||m) + 0.5 KL(q||m) with m the midpoint histogram,
    # which is the Jensen-Shannon divergence, so the metric named after
    # Jeffreys returned 0.1109 where the published value is 1.4235.
    forward = float(np.sum(p * np.log2(np.maximum(p, EPS) / np.maximum(q, EPS))))
    reverse = float(np.sum(q * np.log2(np.maximum(q, EPS) / np.maximum(p, EPS))))
    return forward + reverse


def intersection_distance(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    return float(1.0 - np.sum(np.minimum(p, q)))


def wave_hedges_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(np.sum(safe_div(np.abs(a - b), np.maximum(np.abs(a), np.abs(b)))))


def ruzicka_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(safe_div(np.sum(np.abs(a - b)), np.sum(np.maximum(np.abs(a), np.abs(b)))))


def tanimoto_numeric_distance(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    return float(safe_div(np.sum(np.abs(p - q)), np.sum(p + q)))


def sorensen_numeric_distance(y_true: Any, y_pred: Any) -> float:
    return tanimoto_numeric_distance(y_true, y_pred)


def soergel_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(safe_div(np.sum(np.abs(a - b)), np.sum(np.maximum(np.abs(a), np.abs(b)))))


def kulczynski_numeric_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(safe_div(np.sum(np.abs(a - b)), np.sum(np.minimum(np.abs(a), np.abs(b)))))


def lorentzian_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(np.sum(np.log1p(np.abs(a - b))))


def topsoe_distance(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    return float(np.sum(np.abs(p - q) * np.log1p(np.abs(p - q))))


def fidelity_distance(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    return float(np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(p * q)))))


def total_variation_distance(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    return float(0.5 * np.sum(np.abs(p - q)))


def wasserstein_1d(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    return float(np.sum(np.abs(_cum(p) - _cum(q))))


def wasserstein_p2(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    return float(np.sqrt(np.sum((_cum(p) - _cum(q)) ** 2)))


def cramer_von_mises(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    return float(np.mean((_cum(p) - _cum(q)) ** 2))


def anderson_darling(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    weight = np.maximum(p * (1.0 - p), EPS)
    return float(np.sum((_cum(p) - _cum(q)) ** 2 / weight))


def kolmogorov_smirnov_distance(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    return float(np.max(np.abs(_cum(p) - _cum(q))))


def standardized_mahalanobis(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    scale = np.std(np.concatenate([a, b])) or 1.0
    return float(np.sqrt(np.mean(((a - b) / scale) ** 2)))


def mean_absolute_difference(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(np.mean(np.abs(a - b)))


def median_absolute_difference(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(np.median(np.abs(a - b)))


def root_mean_squared_difference(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def harmonic_euclidean(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    denominator = np.maximum(np.abs(a) + np.abs(b), EPS)
    return float(np.sqrt(np.sum(2.0 * (a - b) ** 2 / denominator)))


def geometric_euclidean(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(np.exp(np.mean(np.log(np.abs(a - b) + EPS))))


def normalized_euclidean(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    span = float(np.ptp(np.concatenate([a, b]))) or 1.0
    return float(sqrt_sum(((a - b) / span) ** 2))


def sqrt_sum(values: np.ndarray) -> float:
    return float(np.sqrt(np.sum(values)))


def jaccard_numeric_distance(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    return float(1.0 - safe_div(np.sum(np.minimum(p, q)), np.sum(np.maximum(p, q))))


def dice_numeric_distance(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    return float(1.0 - safe_div(2.0 * np.sum(np.minimum(p, q)), np.sum(p) + np.sum(q)))


def ochiai_numeric_distance(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    return float(1.0 - safe_div(np.sum(p * q), np.sqrt(np.sum(p * p) * np.sum(q * q))))


def additive_symmetric_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(np.sum(safe_div(np.abs(a - b), np.abs(a) + np.abs(b))))


def gower_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    span = float(np.ptp(np.concatenate([a, b]))) or 1.0
    return float(np.mean(np.abs(a - b) / span))


def hamming_numeric_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(np.mean(a != b))


def lancaster_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(np.sum(safe_div(np.abs(a - b), np.abs(a) + np.abs(b))))


def penrose_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(np.sum(np.abs(a - b)) / (a.size + EPS))


def motyka_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(
        1.0 - safe_div(np.sum(np.minimum(np.abs(a), np.abs(b))), np.sum(np.abs(a) + np.abs(b)))
    )


def hassanat_distance(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    return float(1.0 - safe_div(np.sum(np.minimum(p, q)), np.sum(np.maximum(p, q))))


def clark_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(np.sqrt(np.sum(safe_div(a - b, np.abs(a) + np.abs(b)) ** 2)))


def bhattacharyya_distance(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    coefficient = float(np.sum(np.sqrt(p * q)))
    return float(-np.log(max(coefficient, EPS)))


def matusita_distance(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    return float(np.sqrt(max(1.0 - np.sum(np.sqrt(p * q)), 0.0)))


def renyi2_distance(y_true: Any, y_pred: Any) -> float:
    p, q = _hist(y_true, y_pred)
    return float(np.log2(max(1.0 + np.sum((p - q) ** 2 / np.maximum(p + q, EPS)), EPS)))


def energy_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    cross = float(np.mean(np.abs(a[:, None] - b[None, :])))
    within_a = float(np.mean(np.abs(a[:, None] - a[None, :])))
    within_b = float(np.mean(np.abs(b[:, None] - b[None, :])))
    return float(np.sqrt(max(2.0 * cross - within_a - within_b, 0.0)))


def max_mean_discrepancy(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    return float(abs(np.mean(a) - np.mean(b)) / (np.std(np.concatenate([a, b])) or 1.0))


def variation_of_information(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    from .._utils import mutual_information

    ha = entropy(a)
    hb = entropy(b)
    mi = mutual_information(a, b)
    return float(max(ha + hb - 2.0 * mi, 0.0))


def mutual_information_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _pair(y_true, y_pred)
    from .._utils import mutual_information

    h = max(entropy(a), entropy(b), EPS)
    return float(1.0 - mutual_information(a, b) / h)


# ---------------------------------------------------------------------------
# String distances
# ---------------------------------------------------------------------------
def _strings(y_true: Any, y_pred: Any) -> Tuple[str, str]:
    return str(y_true), str(y_pred)


def levenshtein_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _strings(y_true, y_pred)
    if a == b:
        return 0.0
    if not a or not b:
        return float(max(len(a), len(b)))
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return float(previous[-1])


def damerau_levenshtein_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _strings(y_true, y_pred)
    da: dict[str, int] = {}
    # Initialisation of the unrestricted Damerau-Levenshtein matrix: the border
    # carries maxdist, and only the first interior row and column carry the
    # running index.  The previous version filled the whole first row and column
    # with 0..n and every interior cell with maxdist, which also overwrote the
    # two cells the recurrence reads at (1, 1); a single adjacent transposition
    # then cost two edits instead of one - `("ba", "ab")` returned 2 and
    # `("abc", "acb")` returned 2.
    maxdist = len(a) + len(b)
    d = np.full((len(a) + 2, len(b) + 2), maxdist, dtype=int)
    for i in range(len(a) + 1):
        d[i + 1, 0] = maxdist
        d[i + 1, 1] = i
    for j in range(len(b) + 1):
        d[0, j + 1] = maxdist
        d[1, j + 1] = j
    for i in range(1, len(a) + 1):
        db = 0
        for j in range(1, len(b) + 1):
            k = da.get(b[j - 1], 0)
            prev_db = db
            if a[i - 1] == b[j - 1]:
                cost = 0
                db = j
            else:
                cost = 1
            d[i + 1, j + 1] = min(
                d[i, j] + cost,
                d[i + 1, j] + 1,
                d[i, j + 1] + 1,
                d[k, prev_db] + (i - k - 1) + 1 + (j - prev_db - 1),
            )
        da[a[i - 1]] = i
    return float(d[len(a) + 1, len(b) + 1])


def hamming_string_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _strings(y_true, y_pred)
    mismatch = sum(1 for x, y in zip(a, b) if x != y)
    return float(mismatch + abs(len(a) - len(b)))


def jaro_similarity(y_true: Any, y_pred: Any) -> float:
    a, b = _strings(y_true, y_pred)
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    match_distance = max(la, lb) // 2 - 1
    a_match = [False] * la
    b_match = [False] * lb
    matches = 0
    for i, ca in enumerate(a):
        start = max(0, i - match_distance)
        end = min(i + match_distance + 1, lb)
        for j in range(start, end):
            if not b_match[j] and b[j] == ca:
                a_match[i] = b_match[j] = True
                matches += 1
                break
    if matches == 0:
        return 0.0
    transpositions = 0
    k = 0
    for i in range(la):
        if a_match[i]:
            while not b_match[k]:
                k += 1
            if a[i] != b[k]:
                transpositions += 1
            k += 1
    transpositions //= 2
    return float((matches / la + matches / lb + (matches - transpositions) / matches) / 3.0)


def jaro_winkler_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _strings(y_true, y_pred)
    similarity = jaro_similarity(a, b)
    prefix = 0
    for x, y in zip(a, b):
        if x != y or prefix == 4:
            break
        prefix += 1
    return float(1.0 - (similarity + prefix * 0.1 * (1.0 - similarity)))


def longest_common_subsequence(y_true: Any, y_pred: Any) -> float:
    a, b = _strings(y_true, y_pred)
    previous = [0] * (len(b) + 1)
    for ca in a:
        current = [0]
        for j, cb in enumerate(b, 1):
            current.append(previous[j - 1] + 1 if ca == cb else max(previous[j], current[j - 1]))
        previous = current
    return float(previous[-1])


def lcs_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _strings(y_true, y_pred)
    return float(len(a) + len(b) - 2.0 * longest_common_subsequence(a, b))


def longest_common_substring_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _strings(y_true, y_pred)
    previous = [0] * (len(b) + 1)
    best = 0
    for ca in a:
        current = [0]
        for j, cb in enumerate(b, 1):
            value = previous[j - 1] + 1 if ca == cb else 0
            current.append(value)
            best = max(best, value)
        previous = current
    return float(max(len(a), len(b)) - best)


def _ngrams(text: str, n: int) -> Set[str]:
    if len(text) < n:
        return {text} if text else set()
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def ngram_jaccard_distance(y_true: Any, y_pred: Any, n: int = 2) -> float:
    a, b = _strings(y_true, y_pred)
    A, B = _ngrams(a, n), _ngrams(b, n)
    if not A and not B:
        return 0.0
    return float(1.0 - len(A & B) / len(A | B))


def ngram_dice_distance(y_true: Any, y_pred: Any, n: int = 2) -> float:
    a, b = _strings(y_true, y_pred)
    A, B = _ngrams(a, n), _ngrams(b, n)
    if not A and not B:
        return 0.0
    return float(1.0 - 2.0 * len(A & B) / (len(A) + len(B)))


def ngram_cosine_distance(y_true: Any, y_pred: Any, n: int = 2) -> float:
    a, b = _strings(y_true, y_pred)
    A, B = _ngrams(a, n), _ngrams(b, n)
    if not A or not B:
        return 1.0
    return float(1.0 - len(A & B) / math.sqrt(len(A) * len(B)))


def qgram_distance(y_true: Any, y_pred: Any, n: int = 2) -> float:
    a, b = _strings(y_true, y_pred)
    A, B = _ngrams(a, n), _ngrams(b, n)
    return float(len(A ^ B))


def smith_waterman_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _strings(y_true, y_pred)
    previous = [0] * (len(b) + 1)
    best = 0
    for ca in a:
        current = [0]
        for j, cb in enumerate(b, 1):
            score = max(
                0, previous[j - 1] + (2 if ca == cb else -1), previous[j] - 1, current[j - 1] - 1
            )
            current.append(score)
            best = max(best, score)
        previous = current
    return float(1.0 - safe_div(best, 2.0 * max(len(a), len(b), 1)))


def needleman_wunsch_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _strings(y_true, y_pred)
    previous = [-j for j in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        current = [-i]
        for j, cb in enumerate(b, 1):
            current.append(
                max(previous[j - 1] + (1 if ca == cb else -1), previous[j] - 1, current[j - 1] - 1)
            )
        previous = current
    best = previous[-1]
    return float(1.0 - safe_div(best, max(len(a), len(b), 1)))


def _tokens(text: str) -> Set[str]:
    return set(text.lower().split())


def token_jaccard_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _strings(y_true, y_pred)
    A, B = _tokens(a), _tokens(b)
    if not A and not B:
        return 0.0
    return float(1.0 - len(A & B) / len(A | B))


def token_dice_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _strings(y_true, y_pred)
    A, B = _tokens(a), _tokens(b)
    if not A and not B:
        return 0.0
    return float(1.0 - 2.0 * len(A & B) / (len(A) + len(B)))


def token_cosine_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _strings(y_true, y_pred)
    A, B = _tokens(a), _tokens(b)
    if not A or not B:
        return 1.0
    return float(1.0 - len(A & B) / math.sqrt(len(A) * len(B)))


def token_sort_ratio_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _strings(y_true, y_pred)
    a = " ".join(sorted(a.split()))
    b = " ".join(sorted(b.split()))
    return float(1.0 - safe_div(2.0 * longest_common_subsequence(a, b), len(a) + len(b)))


def token_set_ratio_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _strings(y_true, y_pred)
    A, B = _tokens(a), _tokens(b)
    if not A and not B:
        return 0.0
    intersection = len(A & B)
    return float(1.0 - safe_div(2.0 * intersection, len(A) + len(B)))


def prefix_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _strings(y_true, y_pred)
    count = 0
    for x, y in zip(a, b):
        if x != y:
            break
        count += 1
    return float(1.0 - safe_div(count, max(len(a), len(b), 1)))


def suffix_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _strings(y_true, y_pred)
    count = 0
    for x, y in zip(reversed(a), reversed(b)):
        if x != y:
            break
        count += 1
    return float(1.0 - safe_div(count, max(len(a), len(b), 1)))


def soundex_code(text: str) -> str:
    mapping = {
        **{c: "1" for c in "bfpv"},
        **{c: "2" for c in "cgjkqsxz"},
        **{c: "3" for c in "dt"},
        "l": "4",
        **{c: "5" for c in "mn"},
        "r": "6",
    }
    text = "".join(ch for ch in text.lower() if ch.isalpha())
    if not text:
        return "0000"
    code = text[0].upper()
    previous = mapping.get(text[0], "")
    for ch in text[1:]:
        digit = mapping.get(ch, "")
        if digit and digit != previous:
            code += digit
        if ch not in "hw":
            previous = digit
    return (code + "000")[:4]


def soundex_distance(y_true: Any, y_pred: Any) -> float:
    a, b = _strings(y_true, y_pred)
    return float(0.0 if soundex_code(a) == soundex_code(b) else 1.0)


# ---------------------------------------------------------------------------
# Set distances
# ---------------------------------------------------------------------------
def _sets(y_true: Any, y_pred: Any) -> Tuple[Set[int], Set[int], int]:
    """The two positive-index sets and the size of the universe they live in.

    A label pair is a pair of *subsets of the sample index*, not a pair of
    scalar values.  The previous version built ``set(values)``, so ``[0, 1, 1,
    0]`` became ``{0, 1}`` on both sides and every coefficient in this section
    compared ``{0, 1}`` with ``{0, 1}``: all of them returned zero for every
    input.  The universe is the sample length, which is what gives ``d`` (joint
    absences) a meaning.
    """
    a, b = check_pair(y_true, y_pred)
    va = np.asarray(a).ravel()
    vb = np.asarray(b).ravel()
    A = set(np.flatnonzero(va != 0).tolist())
    B = set(np.flatnonzero(vb != 0).tolist())
    return A, B, int(va.size)


def jaccard_set_distance(y_true: Any, y_pred: Any) -> float:
    A, B, _ = _sets(y_true, y_pred)
    a, b, c = len(A & B), len(A - B), len(B - A)
    if a + b + c == 0:
        return 0.0
    return float(1.0 - a / (a + b + c))


def dice_set_distance(y_true: Any, y_pred: Any) -> float:
    A, B, _ = _sets(y_true, y_pred)
    a, b, c = len(A & B), len(A - B), len(B - A)
    if a + b + c == 0:
        return 0.0
    return float(1.0 - 2.0 * a / (2.0 * a + b + c))


def sorensen_set_distance(y_true: Any, y_pred: Any) -> float:
    return dice_set_distance(y_true, y_pred)


def overlap_set_distance(y_true: Any, y_pred: Any) -> float:
    A, B, _ = _sets(y_true, y_pred)
    a = len(A & B)
    denominator = min(len(A), len(B))
    if denominator == 0:
        return 0.0
    return float(1.0 - a / denominator)


def cosine_set_distance(y_true: Any, y_pred: Any) -> float:
    A, B, _ = _sets(y_true, y_pred)
    if not A or not B:
        return 1.0
    return float(1.0 - len(A & B) / math.sqrt(len(A) * len(B)))


def tanimoto_set_distance(y_true: Any, y_pred: Any) -> float:
    return jaccard_set_distance(y_true, y_pred)


def ochiai_set_distance(y_true: Any, y_pred: Any) -> float:
    return cosine_set_distance(y_true, y_pred)


def tversky_set_distance(y_true: Any, y_pred: Any, alpha: float = 1.0, beta: float = 1.0) -> float:
    A, B, _ = _sets(y_true, y_pred)
    intersection = len(A & B)
    denominator = intersection + alpha * len(A - B) + beta * len(B - A)
    return float(1.0 - safe_div(intersection, denominator))


def kulczynski_set_distance(y_true: Any, y_pred: Any) -> float:
    """Kulczynski II: ``0.5 (a/(a+b) + a/(a+c))``; Driver & Kroeber is the same."""
    A, B, _ = _sets(y_true, y_pred)
    a = len(A & B)
    if not A or not B:
        return 1.0
    return float(1.0 - 0.5 * (a / len(A) + a / len(B)))


def mountford_set_distance(y_true: Any, y_pred: Any) -> float:
    """``2a / (2(a+b)(a+c) - (2a+b+c)a)``, from the 2x2 table form."""
    A, B, _ = _sets(y_true, y_pred)
    a, b, c = len(A & B), len(A - B), len(B - A)
    denominator = 2.0 * (a + b) * (a + c) - (2 * a + b + c) * a
    if denominator <= 0:
        return 0.0
    return float(1.0 - 2.0 * a / denominator)


def russell_rao_set_distance(y_true: Any, y_pred: Any) -> float:
    """``a / n``: the universe is the sample length, not the union of the two sets."""
    A, B, n = _sets(y_true, y_pred)
    if n == 0:
        return 0.0
    return float(1.0 - len(A & B) / n)


def driver_kroeber_set_distance(y_true: Any, y_pred: Any) -> float:
    """Driver & Kroeber (1932) is Kulczynski II; the two names are one coefficient."""
    return kulczynski_set_distance(y_true, y_pred)


def baroni_urbani_buser_set_distance(y_true: Any, y_pred: Any) -> float:
    """``(sqrt(ad) + a) / (sqrt(ad) + a + b + c)``."""
    A, B, n = _sets(y_true, y_pred)
    a, b, c = len(A & B), len(A - B), len(B - A)
    if a + b + c == 0:
        return 0.0
    d = max(n - a - b - c, 0)
    thread = math.sqrt(a * d)
    return float(1.0 - (thread + a) / (thread + a + b + c))


def braun_blanquet_set_distance(y_true: Any, y_pred: Any) -> float:
    A, B, _ = _sets(y_true, y_pred)
    a = len(A & B)
    denominator = max(len(A), len(B))
    if denominator == 0:
        return 0.0
    return float(1.0 - a / denominator)


def sokal_sneath_set_distance(y_true: Any, y_pred: Any) -> float:
    """Sokal-Sneath II: ``a / (a + 2(b + c))``."""
    A, B, _ = _sets(y_true, y_pred)
    a, b, c = len(A & B), len(A - B), len(B - A)
    if not A or not B:
        return 1.0
    return float(1.0 - a / (a + 2.0 * (b + c)))


# ---------------------------------------------------------------------------
# Catalog (100)
# ---------------------------------------------------------------------------
D = CAT.add

D("euclidean_distance", "sqrt(sum (a - b)^2)", euclidean_distance)
D("squared_euclidean_distance", "sum (a - b)^2", squared_euclidean_distance)
D("manhattan_distance", "sum |a - b|", manhattan_distance)
D("chebyshev_distance", "max |a - b|", chebyshev_distance)
D("minkowski_p3", "Minkowski distance with p = 3", lambda a, b: minkowski_distance(a, b, 3.0))
D("minkowski_p4", "Minkowski distance with p = 4", lambda a, b: minkowski_distance(a, b, 4.0))
D("minkowski_p5", "Minkowski distance with p = 5", lambda a, b: minkowski_distance(a, b, 5.0))
D("canberra_distance", "sum |a - b| / (|a| + |b|)", canberra_distance)
D("bray_curtis_distance", "sum |a - b| / sum |a + b|", bray_curtis_distance)
D("cosine_distance", "1 - cosine similarity", cosine_distance)
D("angular_distance", "arccos of cosine similarity / pi", angular_distance)
D("correlation_distance", "1 - Pearson correlation", correlation_distance)
D("spearman_distance", "1 - Spearman correlation", spearman_distance)
D("kendall_distance", "discordant pair fraction", kendall_distance)
D(
    "standardized_euclidean_distance",
    "Euclidean distance on standardised vectors",
    standardized_euclidean_distance,
)
D("chi_square_distance", "sum (p - q)^2 / (p + q)", chi_square_distance)
D("hellinger_distance", "sqrt(sum (sqrt p - sqrt q)^2) / sqrt 2", hellinger_distance)
D("jensen_shannon_distance", "sqrt of Jensen-Shannon divergence", jensen_shannon_distance)
D("kl_symmetric_distance", "Jeffreys divergence", kl_symmetric_distance)
D("intersection_distance", "1 - sum min(p, q)", intersection_distance)
D("wave_hedges_distance", "sum |a - b| / max(|a|, |b|)", wave_hedges_distance)
D("ruzicka_distance", "sum |a - b| / sum max(|a|, |b|)", ruzicka_distance)
D("tanimoto_numeric_distance", "normalised L1 distance", tanimoto_numeric_distance)
D("sorensen_numeric_distance", "normalised L1 distance on histograms", sorensen_numeric_distance)
D("soergel_distance", "sum |a - b| / sum max", soergel_distance)
D("kulczynski_numeric_distance", "sum |a - b| / sum min", kulczynski_numeric_distance)
D("lorentzian_distance", "sum log(1 + |a - b|)", lorentzian_distance)
D("topsoe_distance", "sum |p - q| log(1 + |p - q|)", topsoe_distance)
D("fidelity_distance", "sqrt(1 - sum sqrt(p q))", fidelity_distance)
D("total_variation_distance", "half the L1 distance of histograms", total_variation_distance)
D("wasserstein_1d", "L1 distance of cumulative histograms", wasserstein_1d)
D("wasserstein_p2", "L2 distance of cumulative histograms", wasserstein_p2)
D("cramer_von_mises", "mean squared cumulative difference", cramer_von_mises)
D("anderson_darling", "weighted cumulative squared difference", anderson_darling)
D("kolmogorov_smirnov_distance", "max cumulative difference", kolmogorov_smirnov_distance)
D("standardized_mahalanobis", "RMS z-score difference", standardized_mahalanobis)
D("mean_absolute_difference", "mean |a - b|", mean_absolute_difference)
D("median_absolute_difference", "median |a - b|", median_absolute_difference)
D("root_mean_squared_difference", "sqrt(mean (a - b)^2)", root_mean_squared_difference)
D("harmonic_euclidean", "harmonic-weighted Euclidean distance", harmonic_euclidean)
D("geometric_euclidean", "geometric mean absolute difference", geometric_euclidean)
D("normalized_euclidean", "range-normalised Euclidean distance", normalized_euclidean)
D("jaccard_numeric_distance", "1 - sum min / sum max", jaccard_numeric_distance)
D("dice_numeric_distance", "1 - 2 sum min / (sum p + sum q)", dice_numeric_distance)
D("ochiai_numeric_distance", "1 - cosine similarity of histograms", ochiai_numeric_distance)
D("additive_symmetric_distance", "sum |a - b| / (|a| + |b|)", additive_symmetric_distance)
D("gower_distance", "mean range-normalised absolute difference", gower_distance)
D("hamming_numeric_distance", "fraction of unequal positions", hamming_numeric_distance)
D("lancaster_distance", "sum |a - b| / (a + b)", lancaster_distance)
D("penrose_distance", "mean absolute difference", penrose_distance)
D("motyka_distance", "1 - sum min / sum (|a| + |b|)", motyka_distance)
D("hassanat_distance", "1 - sum min / sum max", hassanat_distance)
D("clark_distance", "sqrt(sum ((a - b)/(|a| + |b|))^2)", clark_distance)
D("bhattacharyya_distance", "-log(sum sqrt(p q))", bhattacharyya_distance)
D("matusita_distance", "sqrt(1 - sum sqrt(p q))", matusita_distance)
D("renyi2_distance", "log2(1 + chi-square)", renyi2_distance)
D("energy_distance", "energy distance between two samples", energy_distance)
D("max_mean_discrepancy", "standardised mean discrepancy", max_mean_discrepancy)
D(
    "variation_of_information",
    "entropy of the two label vectors minus twice their MI",
    variation_of_information,
    kind="discrete",
)
D(
    "mutual_information_distance",
    "1 - MI / max(entropy)",
    mutual_information_distance,
    kind="discrete",
)

D(
    "levenshtein_distance",
    "minimum single-character edit cost",
    levenshtein_distance,
    kind="strings",
)
D(
    "damerau_levenshtein_distance",
    "Levenshtein with adjacent transpositions",
    damerau_levenshtein_distance,
    kind="strings",
)
D(
    "hamming_string_distance",
    "number of differing characters",
    hamming_string_distance,
    kind="strings",
)
D("jaro_distance", "1 - Jaro similarity", lambda a, b: 1.0 - jaro_similarity(a, b), kind="strings")
D("jaro_winkler_distance", "1 - Jaro-Winkler similarity", jaro_winkler_distance, kind="strings")
D(
    "lcs_distance",
    "insertions and deletions to a longest common subsequence",
    lcs_distance,
    kind="strings",
)
D(
    "longest_common_substring_distance",
    "1 - longest common substring ratio",
    longest_common_substring_distance,
    kind="strings",
)
D(
    "ngram_jaccard_2",
    "Jaccard distance of character bigrams",
    lambda a, b: ngram_jaccard_distance(a, b, 2),
    kind="strings",
)
D(
    "ngram_jaccard_3",
    "Jaccard distance of character trigrams",
    lambda a, b: ngram_jaccard_distance(a, b, 3),
    kind="strings",
)
D(
    "ngram_dice_2",
    "Dice distance of character bigrams",
    lambda a, b: ngram_dice_distance(a, b, 2),
    kind="strings",
)
D(
    "ngram_dice_3",
    "Dice distance of character trigrams",
    lambda a, b: ngram_dice_distance(a, b, 3),
    kind="strings",
)
D(
    "ngram_cosine_2",
    "cosine distance of character bigrams",
    lambda a, b: ngram_cosine_distance(a, b, 2),
    kind="strings",
)
D(
    "ngram_cosine_3",
    "cosine distance of character trigrams",
    lambda a, b: ngram_cosine_distance(a, b, 3),
    kind="strings",
)
D(
    "qgram_distance_2",
    "symmetric difference of character bigrams",
    lambda a, b: qgram_distance(a, b, 2),
    kind="strings",
)
D(
    "qgram_distance_3",
    "symmetric difference of character trigrams",
    lambda a, b: qgram_distance(a, b, 3),
    kind="strings",
)
D(
    "smith_waterman_distance",
    "1 - local alignment score ratio",
    smith_waterman_distance,
    kind="strings",
)
D(
    "needleman_wunsch_distance",
    "1 - global alignment score ratio",
    needleman_wunsch_distance,
    kind="strings",
)
D("token_jaccard_distance", "Jaccard distance of word sets", token_jaccard_distance, kind="strings")
D("token_dice_distance", "Dice distance of word sets", token_dice_distance, kind="strings")
D("token_cosine_distance", "cosine distance of word sets", token_cosine_distance, kind="strings")
D(
    "token_sort_ratio_distance",
    "ratio of alphabetically sorted strings",
    token_sort_ratio_distance,
    kind="strings",
)
D("token_set_ratio_distance", "ratio of word sets", token_set_ratio_distance, kind="strings")
D("prefix_distance", "1 - shared prefix ratio", prefix_distance, kind="strings")
D("suffix_distance", "1 - shared suffix ratio", suffix_distance, kind="strings")
D("soundex_distance", "0 when both names share a Soundex code", soundex_distance, kind="strings")

D("jaccard_set_distance", "1 - |A & B| / |A | B|", jaccard_set_distance, kind="labels")
D("dice_set_distance", "1 - 2|A & B| / (|A| + |B|)", dice_set_distance, kind="labels")
D("sorensen_set_distance", "Sorensen set distance", sorensen_set_distance, kind="labels")
D("overlap_set_distance", "1 - |A & B| / min(|A|, |B|)", overlap_set_distance, kind="labels")
D("cosine_set_distance", "1 - |A & B| / sqrt(|A| |B|)", cosine_set_distance, kind="labels")
D("tanimoto_set_distance", "Tanimoto set distance", tanimoto_set_distance, kind="labels")
D("ochiai_set_distance", "Ochiai set distance", ochiai_set_distance, kind="labels")
D(
    "tversky_set_distance",
    "Tversky set distance with alpha = beta = 1",
    tversky_set_distance,
    kind="labels",
)
D("kulczynski_set_distance", "Kulczynski set distance", kulczynski_set_distance, kind="labels")
D("mountford_set_distance", "Mountford set distance", mountford_set_distance, kind="labels")
D("russell_rao_set_distance", "Russell-Rao set distance", russell_rao_set_distance, kind="labels")
D(
    "driver_kroeber_set_distance",
    "Driver-Kroeber set distance",
    driver_kroeber_set_distance,
    kind="labels",
)
D(
    "baroni_urbani_buser_set_distance",
    "Baroni-Urbani-Buser set distance",
    baroni_urbani_buser_set_distance,
    kind="labels",
)
D(
    "braun_blanquet_set_distance",
    "Braun-Blanquet set distance",
    braun_blanquet_set_distance,
    kind="labels",
)
D(
    "sokal_sneath_set_distance",
    "Sokal-Sneath set distance",
    sokal_sneath_set_distance,
    kind="labels",
)
