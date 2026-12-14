"""Small, dependency-free numeric helpers shared by the metric families.

Only NumPy is required.  Every helper returns plain ``float``/``ndarray`` and
never mutates its inputs.  The functions here are intentionally private; the
public surface is the metric catalog.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple, overload

import numpy as np

EPS = 1e-12


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------
def as_array(x: Any, name: str = "y_true") -> np.ndarray:
    arr = np.asarray(x)
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    return arr


def check_pair(y_true: Any, y_pred: Any) -> Tuple[np.ndarray, np.ndarray]:
    a = as_array(y_true, "y_true")
    b = as_array(y_pred, "y_pred")
    if a.shape != b.shape:
        raise ValueError(f"y_true and y_pred must have the same shape, got {a.shape} and {b.shape}")
    return a, b


#: Kinds whose two arguments are paired arrays of identical shape.
PAIRED_KINDS = frozenset(
    {
        "continuous",
        "series",
        "vectors",
        "discrete",
        "labels",
        "multilabel",
        "scores",
        "ratings",
    }
)

#: Kinds whose second argument describes each row of the first, so the row count
#: must agree while the column count legitimately differs (labels against a
#: probability matrix, features against cluster labels).
ROW_ALIGNED_KINDS = frozenset(
    {
        "proba",
        "features_labels",
        "clusters",
        "intervals",
        "samples",
        "distribution",
        "distribution_real",
        "distribution_positive",
        "distribution_unit",
        "distribution_count",
    }
)


def _require_finite(name: str, arr: np.ndarray, which: str) -> None:
    if arr.dtype.kind != "f":
        return
    if not np.isfinite(arr).all():
        raise ValueError(
            f"{name} received NaN or infinity in {which}: {arr.shape} has "
            f"{int((~np.isfinite(arr)).sum())} non-finite entries. A metric cannot "
            "compare missing values, so drop or impute them first "
            "(``numpy.isfinite`` tells you which rows)."
        )


def check_metric_inputs(name: str, kind: str, y_true: Any, y_pred: Any) -> None:
    """Reject inputs that cannot describe the same observations.

    Every metric compares two things row by row. The families that used
    :func:`check_pair` enforced that; ``agreement``, ``clustering``,
    ``information`` and two ``probability`` metrics did not, so a caller who
    dropped a row from one array got a plausible number instead of an error.
    This runs once per public call, before the metric sees anything.
    """

    if kind == "strings":
        return
    try:
        a = np.asarray(y_true)
        b = np.asarray(y_pred)
    except Exception:  # noqa: BLE001 - ragged input; the metric reports it better
        return
    if a.ndim == 0 or b.ndim == 0:
        return
    if a.size == 0 or b.size == 0:
        raise ValueError(
            f"{name} needs at least one observation; got shapes {a.shape} and {b.shape}"
        )
    if kind in PAIRED_KINDS:
        if a.shape != b.shape:
            raise ValueError(
                f"{name} compares two arrays of the same shape; got {a.shape} and "
                f"{b.shape}. Both arguments must describe the same observations."
            )
        if kind == "ratings":
            # Every agreement formula is a formula *between* raters: kappa
            # contrasts at least two columns of the items-by-raters table.  A
            # single-rater table used to reach the metric and fail with an
            # ``IndexError`` from ``mat[:, 1]``, or leak "mean of empty slice"
            # from NumPy, neither of which named the argument at fault.
            for arr, which in ((a, "the first input"), (b, "the second input")):
                if arr.ndim == 2 and arr.shape[1] < 2:
                    raise ValueError(
                        f"{name} needs at least two raters; {which} is {arr.shape}, "
                        "so there is no second column to agree with. Pass an "
                        "items-by-raters table with two or more columns."
                    )
    elif a.shape[0] != b.shape[0]:
        raise ValueError(
            f"{name} compares rows, so both inputs need the same number of them; "
            f"got {a.shape[0]} rows in one and {b.shape[0]} in the other "
            f"({a.shape} vs {b.shape})."
        )
    _require_finite(name, a, "the first input")
    _require_finite(name, b, "the second input")


def as_float(x: Any, name: str = "values") -> np.ndarray:
    arr = as_array(x, name)
    try:
        return arr.astype(float)
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise ValueError(f"{name} must be numeric") from exc


def check_pair_float(y_true: Any, y_pred: Any) -> Tuple[np.ndarray, np.ndarray]:
    a, b = check_pair(y_true, y_pred)
    try:
        return a.astype(float), b.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("y_true and y_pred must be numeric") from exc


@overload
def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float: ...


@overload
def safe_div(
    numerator: np.ndarray, denominator: np.ndarray, default: float = 0.0
) -> np.ndarray: ...


@overload
def safe_div(numerator: Any, denominator: Any, default: float = 0.0) -> Any: ...


def safe_div(numerator: Any, denominator: Any, default: float = 0.0) -> Any:
    """Element-wise division where ``0 / 0`` and ``x / 0`` become ``default``."""

    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    out = np.full(np.broadcast(num, den).shape, float(default), dtype=float)
    mask = np.abs(den) > EPS
    if out.ndim == 0:
        return float(num / den) if bool(mask) else float(default)
    np.divide(num, den, out=out, where=mask)
    return out


def mean_or(value: Any, default: float = 0.0) -> float:
    arr = np.asarray(value, dtype=float)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return float(default)
    return float(np.mean(arr))


def nan_to_num(value: float, default: float = 0.0) -> float:
    return float(value) if np.isfinite(value) else float(default)


# ---------------------------------------------------------------------------
# Classification counts
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ClassCounts:
    labels: np.ndarray
    tp: np.ndarray
    fp: np.ndarray
    fn: np.ndarray
    tn: np.ndarray
    support: np.ndarray

    @property
    def total(self) -> int:
        return int(self.support.sum())

    @property
    def micro(self) -> Dict[str, float]:
        tp = float(self.tp.sum())
        fp = float(self.fp.sum())
        fn = float(self.fn.sum())
        tn = float(self.tn.sum())
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def resolve_pos_label(labels: Iterable[Any], pos_label: Any = None) -> Any:
    values = list(labels)
    if pos_label is not None:
        return pos_label
    if 1 in values:
        return 1
    return values[-1]


def class_counts(
    y_true: Any,
    y_pred: Any,
    labels: Optional[Sequence[Any]] = None,
    pos_label: Any = None,
    sample_weight: Optional[Any] = None,
) -> ClassCounts:
    """One-vs-rest counts for every label (or every column for multilabel)."""

    yt, yp = check_pair(y_true, y_pred)
    weights = None
    if sample_weight is not None:
        weights = np.asarray(sample_weight, dtype=float)
        if weights.ndim == 2:
            weights = weights.ravel()
        if weights.size != yt.shape[0]:
            raise ValueError("sample_weight must have one entry per sample")
        if np.any(weights < 0):
            raise ValueError("sample_weight must be non-negative")

    if yt.ndim == 2:
        t = yt.astype(bool)
        p = yp.astype(bool)
        if weights is None:
            w = np.ones(t.shape[0], dtype=float)
        else:
            w = weights
        tp = (t & p).astype(float).T @ w
        fp = (~t & p).astype(float).T @ w
        fn = (t & ~p).astype(float).T @ w
        tn = (~t & ~p).astype(float).T @ w
        support = t.astype(float).T @ w
        idx = np.arange(yt.shape[1])
        return ClassCounts(idx, tp, fp, fn, tn, support)

    yt = yt.ravel()
    yp = yp.ravel()
    if weights is None:
        w = np.ones(yt.size, dtype=float)
    else:
        w = weights
    if labels is None:
        label_values = np.union1d(np.unique(yt), np.unique(yp))
    else:
        label_values = np.asarray(labels)
    if label_values.size == 0:
        raise ValueError("no labels present")

    tp = np.array([np.sum(w * ((yt == c) & (yp == c))) for c in label_values], dtype=float)
    fp = np.array([np.sum(w * ((yt != c) & (yp == c))) for c in label_values], dtype=float)
    fn = np.array([np.sum(w * ((yt == c) & (yp != c))) for c in label_values], dtype=float)
    tn = np.array([np.sum(w * ((yt != c) & (yp != c))) for c in label_values], dtype=float)
    support = np.array([np.sum(w * (yt == c)) for c in label_values], dtype=float)
    return ClassCounts(label_values, tp, fp, fn, tn, support)


def binary_counts(
    y_true: Any, y_pred: Any, pos_label: Any = None
) -> Tuple[float, float, float, float]:
    yt, yp = check_pair(y_true, y_pred)
    if yt.ndim != 1:
        raise ValueError("binary metrics expect one-dimensional labels")
    labels = np.unique(np.concatenate([yt.ravel(), yp.ravel()]))
    if labels.size > 2:
        raise ValueError(f"binary metric received {labels.size} classes; use a multiclass metric")
    pos = resolve_pos_label(labels, pos_label)
    tp = float(np.sum((yt == pos) & (yp == pos)))
    fp = float(np.sum((yt != pos) & (yp == pos)))
    fn = float(np.sum((yt == pos) & (yp != pos)))
    tn = float(np.sum((yt != pos) & (yp != pos)))
    return tp, fp, fn, tn


def positive_index(counts: ClassCounts, pos_label: Any = None) -> int:
    if counts.labels.size == 0:
        return 0
    if pos_label is None:
        pos_label = resolve_pos_label(counts.labels)
    matches = np.where(counts.labels == pos_label)[0]
    if matches.size:
        return int(matches[0])
    return int(counts.labels.size - 1)


def stat_values(counts: ClassCounts, stat: str, beta: float = 1.0) -> np.ndarray:
    if stat == "f1":
        stat, beta = "fbeta", 1.0
    tp, fp, fn, tn = counts.tp, counts.fp, counts.fn, counts.tn
    if stat == "precision":
        return np.asarray(safe_div(tp, tp + fp), dtype=float)
    if stat == "recall":
        return np.asarray(safe_div(tp, tp + fn), dtype=float)
    if stat == "specificity":
        return np.asarray(safe_div(tn, tn + fp), dtype=float)
    if stat == "npv":
        return np.asarray(safe_div(tn, tn + fn), dtype=float)
    if stat == "fpr":
        return np.asarray(safe_div(fp, fp + tn), dtype=float)
    if stat == "fnr":
        return np.asarray(safe_div(fn, fn + tp), dtype=float)
    if stat == "jaccard":
        return np.asarray(safe_div(tp, tp + fp + fn), dtype=float)
    if stat == "dice":
        return np.asarray(safe_div(2 * tp, 2 * tp + fp + fn), dtype=float)
    if stat == "fbeta":
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        b2 = beta * beta
        return np.asarray(
            safe_div((1 + b2) * precision * recall, b2 * precision + recall), dtype=float
        )
    raise ValueError(f"unknown statistic {stat!r}")


def aggregate_stat(
    counts: ClassCounts,
    stat: str,
    average: str = "macro",
    pos_label: Any = None,
    beta: float = 1.0,
) -> float:
    """Aggregate a per-class statistic with micro/macro/weighted averaging."""

    if stat == "f1":
        stat, beta = "fbeta", 1.0
    values = np.asarray(stat_values(counts, stat, beta=beta), dtype=float)

    if average == "binary":
        idx = positive_index(counts, pos_label)
        return float(values[idx])

    if average == "micro":
        tp, fp, fn, tn = (
            counts.tp.sum(),
            counts.fp.sum(),
            counts.fn.sum(),
            counts.tn.sum(),
        )
        if stat == "precision":
            return float(safe_div(tp, tp + fp))
        if stat == "recall":
            return float(safe_div(tp, tp + fn))
        if stat == "specificity":
            return float(safe_div(tn, tn + fp))
        if stat == "npv":
            return float(safe_div(tn, tn + fn))
        if stat == "fpr":
            return float(safe_div(fp, fp + tn))
        if stat == "fnr":
            return float(safe_div(fn, fn + tp))
        if stat == "jaccard":
            return float(safe_div(tp, tp + fp + fn))
        if stat == "dice":
            return float(safe_div(2 * tp, 2 * tp + fp + fn))
        if stat == "fbeta":
            precision = float(safe_div(tp, tp + fp))
            recall = float(safe_div(tp, tp + fn))
            b2 = beta * beta
            return float(safe_div((1 + b2) * precision * recall, b2 * precision + recall))
        raise ValueError(f"unknown statistic {stat!r}")

    if average == "macro":
        return float(np.mean(values))

    if average == "weighted":
        support = counts.support
        total = float(support.sum())
        if total <= 0:
            return float(np.mean(values))
        return float(np.sum(values * support) / total)

    if average == "samples":
        # For a single-label vector, "samples" is plain accuracy of the label
        # choice across classes; for multilabel it is handled by callers.
        return float(np.mean(values))

    raise ValueError(f"unknown average {average!r}")


def multilabel_samples(
    y_true: Any,
    y_pred: Any,
    stat: str,
    beta: float = 1.0,
) -> float:
    yt, yp = check_pair(y_true, y_pred)
    if yt.ndim != 2:
        raise ValueError("samples averaging requires a 2-D indicator matrix")
    t = yt.astype(bool)
    p = yp.astype(bool)
    if stat == "precision":
        return float(np.mean(safe_div((t & p).sum(axis=1), p.sum(axis=1))))
    if stat == "recall":
        return float(np.mean(safe_div((t & p).sum(axis=1), t.sum(axis=1))))
    if stat == "fbeta" or stat == "f1":
        precision = safe_div((t & p).sum(axis=1), p.sum(axis=1))
        recall = safe_div((t & p).sum(axis=1), t.sum(axis=1))
        b2 = beta * beta
        return float(np.mean(safe_div((1 + b2) * precision * recall, b2 * precision + recall)))
    if stat == "jaccard":
        return float(np.mean(safe_div((t & p).sum(axis=1), (t | p).sum(axis=1))))
    if stat == "dice":
        return float(np.mean(safe_div(2 * (t & p).sum(axis=1), (t.sum(axis=1) + p.sum(axis=1)))))
    raise ValueError(f"unknown statistic {stat!r}")


def hamming(y_true: Any, y_pred: Any) -> float:
    yt, yp = check_pair(y_true, y_pred)
    return float(np.mean(yt != yp))


# ---------------------------------------------------------------------------
# Ranking helpers
# ---------------------------------------------------------------------------
def rankdata(values: Any) -> np.ndarray:
    """Average ranks (1-based), matching scipy.stats.rankdata(method='average')."""

    arr = np.asarray(values, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(arr.size, dtype=float)
    sorted_arr = arr[order]
    i = 0
    while i < arr.size:
        j = i
        while j + 1 < arr.size and sorted_arr[j + 1] == sorted_arr[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def ranking_relevance(y_true: Any, y_score: Any, pos_label: Any = None) -> np.ndarray:
    yt, ys = check_pair(y_true, y_score)
    yt = yt.ravel()
    ys = np.asarray(ys, dtype=float).ravel()
    if np.issubdtype(yt.dtype, np.number) and set(np.unique(yt)).issubset({0, 1}):
        rel = yt.astype(float)
    else:
        labels = np.unique(yt)
        pos = resolve_pos_label(labels, pos_label)
        rel = (yt == pos).astype(float)
    order = np.argsort(-ys, kind="mergesort")
    return rel[order]


def precision_at(rel: np.ndarray, k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    k = min(int(k), rel.size)
    if k == 0:
        return 0.0
    return float(np.sum(rel[:k]) / k)


def recall_at(rel: np.ndarray, k: int) -> float:
    total = float(rel.sum())
    if total <= 0:
        return 0.0
    k = min(int(k), rel.size)
    return float(np.sum(rel[:k]) / total)


def average_precision_at(rel: np.ndarray, k: Optional[int] = None) -> float:
    total = float(rel.sum())
    if total <= 0:
        return 0.0
    n = rel.size if k is None else min(int(k), rel.size)
    hits = 0.0
    score = 0.0
    for i in range(n):
        if rel[i] > 0:
            hits += 1.0
            score += hits / (i + 1.0)
    return float(score / total)


def dcg_at(rel: np.ndarray, k: int, gain: str = "exp") -> float:
    k = min(int(k), rel.size)
    if k <= 0:
        return 0.0
    positions = np.arange(1, k + 1, dtype=float)
    discounts = 1.0 / np.log2(positions + 1.0)
    if gain == "exp":
        gains = np.power(2.0, rel[:k]) - 1.0
    elif gain == "linear":
        gains = rel[:k]
    else:
        raise ValueError(f"unknown gain {gain!r}")
    return float(np.sum(gains * discounts))


def ndcg_at(rel: np.ndarray, k: int, gain: str = "exp") -> float:
    ideal = np.sort(rel)[::-1]
    idcg = dcg_at(ideal, k, gain=gain)
    if idcg <= 0:
        return 0.0
    return float(dcg_at(rel, k, gain=gain) / idcg)


def reciprocal_rank_at(rel: np.ndarray, k: Optional[int] = None) -> float:
    n = rel.size if k is None else min(int(k), rel.size)
    for i in range(n):
        if rel[i] > 0:
            return float(1.0 / (i + 1))
    return 0.0


def hits_at(rel: np.ndarray, k: int) -> float:
    return float(np.any(rel[: min(int(k), rel.size)] > 0))


def err_at(rel: np.ndarray, k: int, max_relevance: float = 1.0) -> float:
    n = min(int(k), rel.size)
    score = 0.0
    continuation = 1.0
    for i in range(n):
        r = min(float(rel[i]) / max_relevance, 1.0) if max_relevance else float(rel[i] > 0)
        score += continuation * r / (i + 1.0)
        continuation *= 1.0 - r
    return float(score)


def rbp_at(rel: np.ndarray, k: int, p: float = 0.8) -> float:
    n = min(int(k), rel.size)
    return float((1.0 - p) * np.sum(rel[:n] * np.power(p, np.arange(n))))


def roc_auc_binary(y_true: Any, y_score: Any, pos_label: Any = None) -> float:
    yt, ys = check_pair(y_true, y_score)
    yt = yt.ravel()
    ys = np.asarray(ys, dtype=float).ravel()
    labels = np.unique(yt)
    pos = resolve_pos_label(labels, pos_label)
    pos_mask = yt == pos
    n_pos = int(pos_mask.sum())
    n_neg = int((~pos_mask).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(ys)
    return float((ranks[pos_mask].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_curve(y_true: Any, y_score: Any) -> Tuple[np.ndarray, np.ndarray]:
    yt, ys = check_pair(y_true, y_score)
    rel = (yt.ravel() == resolve_pos_label(np.unique(yt))).astype(float)
    order = np.argsort(-np.asarray(ys, dtype=float).ravel(), kind="mergesort")
    rel = rel[order]
    tp = np.cumsum(rel)
    fp = np.cumsum(1.0 - rel)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, max(tp[-1], 1.0))
    return np.r_[1.0, precision], np.r_[0.0, recall]


def binary_entropy(p: float) -> float:
    p = float(np.clip(p, EPS, 1.0 - EPS))
    return float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))


def trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    trapezoid_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(trapezoid_fn(y, x))


# ---------------------------------------------------------------------------
# Discrete information helpers
# ---------------------------------------------------------------------------
def discrete_counts(values: Any) -> np.ndarray:
    arr = np.asarray(values).ravel()
    _, counts = np.unique(arr, return_counts=True)
    return counts.astype(float)


def entropy(values: Any, base: float = 2.0) -> float:
    counts = discrete_counts(values)
    if counts.size == 0:
        return 0.0
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log(probs)) / np.log(base))


def joint_entropy(x: Any, y: Any, base: float = 2.0) -> float:
    a = np.asarray(x).ravel()
    b = np.asarray(y).ravel()
    if a.shape != b.shape:
        raise ValueError("x and y must have the same length")
    pairs = np.stack([a, b], axis=1)
    _, counts = np.unique(pairs, axis=0, return_counts=True)
    probs = counts / counts.sum()
    return float(-np.sum(probs * np.log(probs)) / np.log(base))


def mutual_information(x: Any, y: Any, base: float = 2.0) -> float:
    return float(entropy(x, base) + entropy(y, base) - joint_entropy(x, y, base))


def kl_divergence(p: Any, q: Any, base: float = 2.0) -> float:
    p = np.asarray(p, dtype=float).ravel()
    q = np.asarray(q, dtype=float).ravel()
    if p.shape != q.shape:
        raise ValueError("p and q must have the same shape")
    if np.any(p < 0) or np.any(q < 0):
        raise ValueError("distributions must be non-negative")
    ps = p.sum()
    qs = q.sum()
    if ps <= 0 or qs <= 0:
        raise ValueError("distributions must have positive mass")
    p = p / ps
    q = q / qs
    mask = p > 0
    if np.any(q[mask] <= 0):
        return float("inf")
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])) / np.log(base))


# ---------------------------------------------------------------------------
# Correlation helpers
# ---------------------------------------------------------------------------
def pearson(x: Any, y: Any) -> float:
    a = np.asarray(x, dtype=float).ravel()
    b = np.asarray(y, dtype=float).ravel()
    if a.size != b.size:
        raise ValueError("x and y must have the same length")
    if a.size < 2:
        return 0.0
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    if denom <= EPS:
        return 0.0
    return float(np.sum(a * b) / denom)


def kendall_tau_b(x: Any, y: Any) -> float:
    a = np.asarray(x, dtype=float).ravel()
    b = np.asarray(y, dtype=float).ravel()
    n = a.size
    if n < 2:
        return 0.0
    concordant = discordant = 0.0
    ties_x = ties_y = 0.0
    for i in range(n - 1):
        dx = a[i + 1 :] - a[i]
        dy = b[i + 1 :] - b[i]
        concordant += float(np.sum((dx * dy) > 0))
        discordant += float(np.sum((dx * dy) < 0))
        ties_x += float(np.sum((dx == 0) & (dy != 0)))
        ties_y += float(np.sum((dy == 0) & (dx != 0)))
    denom = np.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    if denom <= EPS:
        return 0.0
    return float((concordant - discordant) / denom)
