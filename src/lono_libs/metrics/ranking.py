"""Ranking and retrieval metrics: 100 order-sensitive measures.

Everything here consumes a relevance vector and a score vector (kind
``scores``).  The family includes precision/recall/F1 at k, NDCG (linear and
exponential gain), average precision, MRR, hit rate, ERR, RBP, lift, ROC/PR
area, partial AUC, top-k accuracy for multiclass scores and multilabel ranking
losses.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .._utils import (
    average_precision_at,
    check_pair,
    dcg_at,
    err_at,
    hits_at,
    ndcg_at,
    pr_curve,
    precision_at,
    ranking_relevance,
    rbp_at,
    recall_at,
    reciprocal_rank_at,
    resolve_pos_label,
    roc_auc_binary,
    safe_div,
    trapezoid,
)
from ..registry import Category

CAT = Category("ranking", kind="scores")


def _rel(y_true: Any, y_pred: Any) -> np.ndarray:
    return ranking_relevance(y_true, y_pred)


def _at(fn: Callable[[np.ndarray, int], float], k: int) -> Callable[[Any, Any], float]:
    def metric(y_true: Any, y_pred: Any) -> float:
        return float(fn(_rel(y_true, y_pred), k))

    return metric


def _f1_at(rel: np.ndarray, k: int) -> float:
    precision = precision_at(rel, k)
    recall = recall_at(rel, k)
    return float(2 * precision * recall / (precision + recall)) if precision + recall > 0 else 0.0


def _lift_at(rel: np.ndarray, k: int) -> float:
    prevalence = float(np.mean(rel))
    return float(safe_div(precision_at(rel, k), prevalence))


def _percent_k(rel: np.ndarray, percent: float) -> int:
    return max(1, int(round(rel.size * percent / 100.0)))


def _percent_metric(
    fn: Callable[[np.ndarray, int], float], percent: float
) -> Callable[[Any, Any], float]:
    def metric(y_true: Any, y_pred: Any) -> float:
        rel = _rel(y_true, y_pred)
        return float(fn(rel, _percent_k(rel, percent)))

    return metric


def roc_auc(y_true: Any, y_pred: Any, pos_label: Any = None) -> float:
    return roc_auc_binary(y_true, y_pred, pos_label)


def average_precision(y_true: Any, y_pred: Any) -> float:
    return average_precision_at(_rel(y_true, y_pred))


def mean_reciprocal_rank(y_true: Any, y_pred: Any) -> float:
    return reciprocal_rank_at(_rel(y_true, y_pred))


def reciprocal_rank(y_true: Any, y_pred: Any) -> float:
    return reciprocal_rank_at(_rel(y_true, y_pred))


def dcg(y_true: Any, y_pred: Any) -> float:
    rel = _rel(y_true, y_pred)
    return dcg_at(rel, rel.size)


def ndcg(y_true: Any, y_pred: Any) -> float:
    rel = _rel(y_true, y_pred)
    return ndcg_at(rel, rel.size)


def pr_auc(y_true: Any, y_pred: Any) -> float:
    precision, recall = pr_curve(y_true, y_pred)
    return trapezoid(precision, recall)


def gini_coefficient(y_true: Any, y_pred: Any) -> float:
    return float(2.0 * roc_auc(y_true, y_pred) - 1.0)


def ks_statistic(y_true: Any, y_pred: Any, pos_label: Any = None) -> float:
    yt, ys = check_pair(y_true, y_pred)
    labels = np.unique(yt)
    pos = resolve_pos_label(labels, pos_label)
    rel = (yt.ravel() == pos).astype(float)
    order = np.argsort(-np.asarray(ys, dtype=float).ravel(), kind="mergesort")
    rel = rel[order]
    tpr = np.cumsum(rel) / max(rel.sum(), 1.0)
    fpr = np.cumsum(1.0 - rel) / max((1.0 - rel).sum(), 1.0)
    return float(np.max(np.abs(tpr - fpr)))


def r_precision(y_true: Any, y_pred: Any) -> float:
    rel = _rel(y_true, y_pred)
    relevant = int(rel.sum())
    return precision_at(rel, relevant) if relevant > 0 else 0.0


def _partial_auc(y_true: Any, y_pred: Any, max_fpr: float) -> float:
    yt, ys = check_pair(y_true, y_pred)
    labels = np.unique(yt)
    pos = resolve_pos_label(labels)
    rel = (yt.ravel() == pos).astype(float)
    order = np.argsort(-np.asarray(ys, dtype=float).ravel(), kind="mergesort")
    rel = rel[order]
    tpr = np.r_[0.0, np.cumsum(rel) / max(rel.sum(), 1.0)]
    fpr = np.r_[0.0, np.cumsum(1.0 - rel) / max((1.0 - rel).sum(), 1.0)]
    keep = fpr <= max_fpr
    if keep.sum() < 2:
        return 0.0
    area = trapezoid(tpr[keep], fpr[keep])
    return float(area / max_fpr) if max_fpr > 0 else 0.0


def precision_at_recall(y_true: Any, y_pred: Any, target: float = 0.8) -> float:
    precision, recall = pr_curve(y_true, y_pred)
    mask = recall >= target
    return float(np.max(precision[mask])) if np.any(mask) else 0.0


def recall_at_precision(y_true: Any, y_pred: Any, target: float = 0.8) -> float:
    precision, recall = pr_curve(y_true, y_pred)
    mask = precision >= target
    return float(np.max(recall[mask])) if np.any(mask) else 0.0


def top_k_accuracy(y_true: Any, y_pred: Any, k: int = 3) -> float:
    yt = np.asarray(y_true).ravel()
    scores = np.asarray(y_pred, dtype=float)
    if scores.ndim != 2:
        raise ValueError("top-k accuracy requires a score matrix (n_samples, n_classes)")
    classes = np.unique(yt)
    if scores.shape[1] < classes.size:
        raise ValueError("score matrix has fewer columns than classes")
    index = np.searchsorted(classes, yt)
    top = np.argsort(-scores, axis=1)[:, : min(k, scores.shape[1])]
    return float(np.mean(np.any(top == index[:, None], axis=1)))


def coverage_error(y_true: Any, y_pred: Any) -> float:
    yt = np.asarray(y_true).astype(bool)
    scores = np.asarray(y_pred, dtype=float)
    if yt.ndim != 2 or scores.shape != yt.shape:
        raise ValueError("coverage error expects two (n_samples, n_labels) matrices")
    order = np.argsort(-scores, axis=1)
    ranks = np.empty_like(order)
    rows = np.arange(yt.shape[0])[:, None]
    ranks[rows, order] = np.arange(yt.shape[1])[None, :]
    # Ties in the scores must be broken by giving every tied label the maximal
    # rank the group would have received, which is what the published definition
    # (Tsoumakas et al. 2010, as implemented by scikit-learn) prescribes.  The
    # argsort above hands out distinct positions instead, so with repeated
    # scores - integers in any real use - the value depended on the sort order.
    worst = np.zeros(yt.shape[0])
    for row in range(yt.shape[0]):
        if not yt[row].any():
            continue
        lowest = float(scores[row][yt[row]].min())
        worst[row] = float(np.sum(scores[row] >= lowest))
    return float(np.mean(worst))


def label_ranking_average_precision(y_true: Any, y_pred: Any) -> float:
    yt = np.asarray(y_true).astype(bool)
    scores = np.asarray(y_pred, dtype=float)
    if yt.ndim != 2 or scores.shape != yt.shape:
        raise ValueError("label ranking expects two (n_samples, n_labels) matrices")
    values = []
    for row in range(yt.shape[0]):
        hits = yt[row]
        total = int(hits.sum())
        if total == 0 or total == yt.shape[1]:
            # A row with no relevant label, or with every label relevant, says
            # nothing about the ranking; the published definition scores it 1.
            values.append(1.0)
            continue
        row_scores = scores[row]
        positions = np.array(
            [int(np.sum(row_scores >= value)) for value in row_scores], dtype=float
        )
        inside = np.array(
            [int(np.sum(row_scores[hits] >= value)) for value in row_scores[hits]],
            dtype=float,
        )
        values.append(float(np.mean(inside / positions[hits])))
    return float(np.mean(values)) if values else 0.0


def label_ranking_loss(y_true: Any, y_pred: Any) -> float:
    yt = np.asarray(y_true).astype(bool)
    scores = np.asarray(y_pred, dtype=float)
    if yt.ndim != 2 or scores.shape != yt.shape:
        raise ValueError("label ranking loss expects two (n_samples, n_labels) matrices")
    losses = np.zeros(yt.shape[0])
    for row in range(yt.shape[0]):
        pos = scores[row][yt[row]]
        neg = scores[row][~yt[row]]
        if pos.size == 0 or neg.size == 0:
            # No ranking to get wrong: the definition counts the step as 0, and
            # dropping the row instead inflated the mean over the rest.
            continue
        pairs = pos.size * neg.size
        wrong = float(np.sum(pos[:, None] <= neg[None, :]))
        losses[row] = wrong / pairs
    return float(np.mean(losses))


# ---------------------------------------------------------------------------
# Catalog (100)
# ---------------------------------------------------------------------------
A = CAT.add

for _k in (1, 3, 5, 10, 20):
    A(f"precision_at_{_k}", f"precision in the top {_k}", _at(precision_at, _k))
    A(f"recall_at_{_k}", f"recall in the top {_k}", _at(recall_at, _k))
    A(f"f1_at_{_k}", f"F1 in the top {_k}", _at(_f1_at, _k))
    A(f"ndcg_at_{_k}", f"NDCG in the top {_k} (exponential gain)", _at(ndcg_at, _k))
    A(
        f"average_precision_at_{_k}",
        f"average precision truncated at {_k}",
        _at(average_precision_at, _k),
    )
    A(f"mrr_at_{_k}", f"reciprocal rank of the first hit within {_k}", _at(reciprocal_rank_at, _k))
    A(f"hit_rate_at_{_k}", f"1 if a relevant item is in the top {_k}", _at(hits_at, _k))
    A(
        f"err_at_{_k}",
        f"expected reciprocal rank within {_k}",
        _at(err_at, _k),
        notes=(
            "The relevance accepted here is binary, so the ERR continuation factor is "
            "always 1 - relevance and the score reduces to the reciprocal rank of the "
            f"first relevant item: it equals mrr_at_{_k} on every input."
        ),
    )
    A(f"rbp_at_{_k}", f"rank-biased precision (p=0.8) within {_k}", _at(rbp_at, _k))
    A(f"lift_at_{_k}", f"precision in the top {_k} divided by prevalence", _at(_lift_at, _k))
    A(
        f"ndcg_linear_at_{_k}",
        f"NDCG within {_k} with linear gain",
        _at(lambda r, k: ndcg_at(r, k, gain="linear"), _k),
    )

A("average_precision", "area under the precision-recall steps", average_precision)
A("mean_reciprocal_rank", "reciprocal rank of the first relevant result", mean_reciprocal_rank)
A("reciprocal_rank", "1 / rank of the first relevant result", reciprocal_rank)
A("roc_auc", "area under the ROC curve", roc_auc)
A("pr_auc", "area under the precision-recall curve", pr_auc)
A("gini_coefficient", "2 x ROC AUC - 1", gini_coefficient)
A("ks_statistic", "max |TPR - FPR|", ks_statistic)
A("dcg", "discounted cumulative gain over the full list", dcg)
A("ndcg", "normalised DCG over the full list", ndcg)
A("r_precision", "precision at the number of relevant items", r_precision)

A(
    "top_2_accuracy",
    "true class in the top 2 scores",
    lambda a, b: top_k_accuracy(a, b, 2),
    kind="proba",
)
A(
    "top_3_accuracy",
    "true class in the top 3 scores",
    lambda a, b: top_k_accuracy(a, b, 3),
    kind="proba",
)
A(
    "top_5_accuracy",
    "true class in the top 5 scores",
    lambda a, b: top_k_accuracy(a, b, 5),
    kind="proba",
)
A(
    "top_10_accuracy",
    "true class in the top 10 scores",
    lambda a, b: top_k_accuracy(a, b, 10),
    kind="proba",
)

A(
    "coverage_error",
    "average number of labels to retrieve for full recall",
    coverage_error,
    kind="multilabel",
    higher_is_better=False,
)
A(
    "label_ranking_average_precision",
    "mean average precision over label rankings",
    label_ranking_average_precision,
    kind="multilabel",
)
A(
    "label_ranking_loss",
    "fraction of incorrectly ordered label pairs",
    label_ranking_loss,
    kind="multilabel",
    higher_is_better=False,
)

for _percent in (1, 5, 10):
    A(
        f"precision_at_{_percent}_percent",
        f"precision at the top {_percent}%",
        _percent_metric(precision_at, _percent),
    )
    A(
        f"recall_at_{_percent}_percent",
        f"recall at the top {_percent}%",
        _percent_metric(recall_at, _percent),
    )

A("f1_at_5_percent", "F1 at the top 5%", _percent_metric(_f1_at, 5))
A("f1_at_10_percent", "F1 at the top 10%", _percent_metric(_f1_at, 10))

A(
    "precision_at_recall_50",
    "precision where recall reaches 50%",
    lambda a, b: precision_at_recall(a, b, 0.5),
)
A(
    "precision_at_recall_80",
    "precision where recall reaches 80%",
    lambda a, b: precision_at_recall(a, b, 0.8),
)
A(
    "precision_at_recall_90",
    "precision where recall reaches 90%",
    lambda a, b: precision_at_recall(a, b, 0.9),
)
A(
    "recall_at_precision_50",
    "recall where precision reaches 50%",
    lambda a, b: recall_at_precision(a, b, 0.5),
)
A(
    "recall_at_precision_80",
    "recall where precision reaches 80%",
    lambda a, b: recall_at_precision(a, b, 0.8),
)
A(
    "recall_at_precision_90",
    "recall where precision reaches 90%",
    lambda a, b: recall_at_precision(a, b, 0.9),
)

A(
    "partial_auc_fpr_10",
    "normalised partial AUC for FPR <= 0.10",
    lambda a, b: _partial_auc(a, b, 0.1),
)
A(
    "partial_auc_fpr_20",
    "normalised partial AUC for FPR <= 0.20",
    lambda a, b: _partial_auc(a, b, 0.2),
)

A(
    "lift_at_10_percent",
    "precision at the top 10% divided by prevalence",
    _percent_metric(_lift_at, 10),
)
A("hit_rate_at_10_percent", "hit rate at the top 10%", _percent_metric(hits_at, 10))
A(
    "average_precision_at_10_percent",
    "average precision at the top 10%",
    _percent_metric(average_precision_at, 10),
)
A(
    "mrr_at_10_percent",
    "reciprocal rank within the top 10%",
    _percent_metric(reciprocal_rank_at, 10),
)
A("err_at_10_percent", "expected reciprocal rank within the top 10%", _percent_metric(err_at, 10))
A("ndcg_at_10_percent", "NDCG within the top 10%", _percent_metric(ndcg_at, 10))

A("dcg_at_5", "DCG in the top 5", _at(dcg_at, 5))
A("dcg_at_10", "DCG in the top 10", _at(dcg_at, 10))
A("dcg_at_20", "DCG in the top 20", _at(dcg_at, 20))

A("precision_at_100", "precision in the top 100", _at(precision_at, 100))
A("recall_at_100", "recall in the top 100", _at(recall_at, 100))
A("average_precision_at_100", "average precision truncated at 100", _at(average_precision_at, 100))
