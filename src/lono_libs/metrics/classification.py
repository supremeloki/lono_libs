"""Classification metrics: 100 label-based quality measures.

The family covers threshold metrics (precision, recall, F-beta, Jaccard),
informedness measures (Youden J, markedness, MCC, kappa), class-imbalance
metrics (G-mean, dominance, class-specific scores) and multilabel variants.

Every function accepts 1-D class labels and, where meaningful, a 2-D binary
indicator matrix.  ``average`` follows the familiar
``micro``/``macro``/``weighted``/``samples`` convention.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .._utils import (
    aggregate_stat,
    binary_counts,
    class_counts,
    multilabel_samples,
    positive_index,
    safe_div,
    stat_values,
)
from ..registry import Category

CAT = Category("classification", kind="labels")


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------
def _make_stat(
    stat: str, average: str, beta: float = 1.0, complement: bool = False
) -> Callable[..., float]:
    internal = "fbeta" if stat == "f1" else stat

    def metric(y_true: Any, y_pred: Any, sample_weight: Any = None, pos_label: Any = None) -> float:
        if average == "samples":
            value = multilabel_samples(y_true, y_pred, internal, beta)
        else:
            counts = class_counts(y_true, y_pred, sample_weight=sample_weight)
            value = aggregate_stat(counts, internal, average, pos_label, beta)
        return float(1.0 - value) if complement else float(value)

    return metric


def accuracy(y_true: Any, y_pred: Any, sample_weight: Any = None) -> float:
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    if yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if yt.ndim == 2:
        return float(np.mean(np.all(yt == yp, axis=1)))
    if sample_weight is None:
        return float(np.mean(yt == yp))
    w = np.asarray(sample_weight, dtype=float).ravel()
    return float(np.sum(w * (yt.ravel() == yp.ravel())) / np.sum(w))


def error_rate(y_true: Any, y_pred: Any, sample_weight: Any = None) -> float:
    return 1.0 - accuracy(y_true, y_pred, sample_weight=sample_weight)


def balanced_accuracy(y_true: Any, y_pred: Any, sample_weight: Any = None) -> float:
    counts = class_counts(y_true, y_pred, sample_weight=sample_weight)
    present = counts.support > 0
    if not np.any(present):
        return 0.0
    return float(np.mean(stat_values(counts, "recall")[present]))


def balanced_error_rate(y_true: Any, y_pred: Any, sample_weight: Any = None) -> float:
    return 1.0 - balanced_accuracy(y_true, y_pred, sample_weight=sample_weight)


def prevalence(y_true: Any, y_pred: Any, pos_label: Any = None) -> float:
    counts = class_counts(y_true, y_pred)
    if counts.total <= 0:
        return 0.0
    return float(counts.support[positive_index(counts, pos_label)] / counts.total)


def prediction_bias(y_true: Any, y_pred: Any, pos_label: Any = None) -> float:
    counts = class_counts(y_true, y_pred)
    if counts.total <= 0:
        return 0.0
    idx = positive_index(counts, pos_label)
    return float((counts.tp[idx] + counts.fp[idx]) / counts.total)


def jaccard_score(
    y_true: Any, y_pred: Any, average: str = "binary", pos_label: Any = None
) -> float:
    return aggregate_stat(class_counts(y_true, y_pred), "jaccard", average, pos_label)


def dice_score(y_true: Any, y_pred: Any, average: str = "binary", pos_label: Any = None) -> float:
    return aggregate_stat(class_counts(y_true, y_pred), "dice", average, pos_label)


def hamming_loss(y_true: Any, y_pred: Any) -> float:
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    if yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    return float(np.mean(yt != yp))


def hamming_score(y_true: Any, y_pred: Any) -> float:
    return 1.0 - hamming_loss(y_true, y_pred)


def zero_one_loss(y_true: Any, y_pred: Any) -> float:
    return 1.0 - accuracy(y_true, y_pred)


def _confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: np.ndarray,
    sample_weight: Any = None,
) -> np.ndarray:
    index = {label: i for i, label in enumerate(labels)}
    matrix = np.zeros((labels.size, labels.size), dtype=float)
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float).ravel()
    for i, (t, p) in enumerate(zip(y_true.ravel(), y_pred.ravel())):
        if t in index and p in index:
            matrix[index[t], index[p]] += 1.0 if weights is None else weights[i]
    return matrix


def matthews_corrcoef(y_true: Any, y_pred: Any, sample_weight: Any = None) -> float:
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    if yt.ndim == 2:
        values = [matthews_corrcoef(yt[:, i], yp[:, i]) for i in range(yt.shape[1])]
        return float(np.mean(values)) if values else 0.0
    counts = class_counts(yt, yp)
    confusion = _confusion_matrix(yt, yp, counts.labels, sample_weight)
    n = confusion.sum()
    if n <= 0:
        return 0.0
    t_sum = confusion.sum(axis=1)
    p_sum = confusion.sum(axis=0)
    cov_ytyp = np.trace(confusion) * n - np.sum(t_sum * p_sum)
    cov_ypyp = n * n - np.sum(p_sum * p_sum)
    cov_ytyt = n * n - np.sum(t_sum * t_sum)
    denom = np.sqrt(max(cov_ypyp, 0.0) * max(cov_ytyt, 0.0))
    return float(cov_ytyp / denom) if denom > 0 else 0.0


def cohens_kappa(y_true: Any, y_pred: Any, sample_weight: Any = None) -> float:
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    if yt.ndim == 2:
        return float(np.mean([cohens_kappa(yt[:, i], yp[:, i]) for i in range(yt.shape[1])]))
    counts = class_counts(yt, yp)
    confusion = _confusion_matrix(yt, yp, counts.labels, sample_weight)
    n = confusion.sum()
    if n <= 0:
        return 0.0
    observed = np.trace(confusion) / n
    expected = float(np.sum(confusion.sum(axis=0) * confusion.sum(axis=1)) / (n * n))
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return float((observed - expected) / (1.0 - expected))


def youden_j(y_true: Any, y_pred: Any, pos_label: Any = None) -> float:
    counts = class_counts(y_true, y_pred)
    idx = positive_index(counts, pos_label)
    return float(stat_values(counts, "recall")[idx] + stat_values(counts, "specificity")[idx] - 1.0)


def informedness(y_true: Any, y_pred: Any, pos_label: Any = None) -> float:
    return youden_j(y_true, y_pred, pos_label)


def markedness(y_true: Any, y_pred: Any, pos_label: Any = None) -> float:
    counts = class_counts(y_true, y_pred)
    idx = positive_index(counts, pos_label)
    return float(stat_values(counts, "precision")[idx] + stat_values(counts, "npv")[idx] - 1.0)


def threat_score(y_true: Any, y_pred: Any, pos_label: Any = None) -> float:
    tp, fp, fn, tn = binary_counts(y_true, y_pred, pos_label)
    return float(safe_div(tp, tp + fp + fn))


def fowlkes_mallows_index(y_true: Any, y_pred: Any, pos_label: Any = None) -> float:
    tp, fp, fn, tn = binary_counts(y_true, y_pred, pos_label)
    return float(safe_div(tp, np.sqrt(max((tp + fp) * (tp + fn), 0.0))))


def geometric_mean_score(y_true: Any, y_pred: Any, pos_label: Any = None) -> float:
    counts = class_counts(y_true, y_pred)
    recall = stat_values(counts, "recall")[counts.support > 0]
    if recall.size == 0:
        return 0.0
    if recall.size == 2:
        return float(np.sqrt(max(recall[0], 0.0) * max(recall[1], 0.0)))
    return float(np.exp(np.mean(np.log(np.clip(recall, 1e-12, 1.0)))))


def dominance(y_true: Any, y_pred: Any, pos_label: Any = None) -> float:
    counts = class_counts(y_true, y_pred)
    idx = positive_index(counts, pos_label)
    return float(stat_values(counts, "recall")[idx] - stat_values(counts, "fpr")[idx])


def index_balanced_accuracy(y_true: Any, y_pred: Any, alpha: float = 1.0) -> float:
    counts = class_counts(y_true, y_pred)
    present = counts.support > 0
    if not np.any(present):
        return 0.0
    recall = stat_values(counts, "recall")[present]
    specificity = stat_values(counts, "specificity")[present]
    return float(np.mean((1.0 + alpha * (recall - specificity)) * recall * specificity))


def diagnostic_odds_ratio(y_true: Any, y_pred: Any, pos_label: Any = None) -> float:
    tp, fp, fn, tn = binary_counts(y_true, y_pred, pos_label)
    return float(safe_div(tp * tn, fp * fn))


def positive_likelihood_ratio(y_true: Any, y_pred: Any, pos_label: Any = None) -> float:
    tp, fp, fn, tn = binary_counts(y_true, y_pred, pos_label)
    return float(safe_div(safe_div(tp, tp + fn), safe_div(fp, fp + tn)))


def negative_likelihood_ratio(y_true: Any, y_pred: Any, pos_label: Any = None) -> float:
    tp, fp, fn, tn = binary_counts(y_true, y_pred, pos_label)
    return float(safe_div(safe_div(fn, fn + tp), safe_div(tn, tn + fp)))


def class_imbalance_ratio(y_true: Any, y_pred: Any) -> float:
    counts = class_counts(y_true, y_pred)
    present = counts.support[counts.support > 0]
    if present.size < 2:
        return 1.0
    return float(present.max() / present.min())


def _fixed(stat: str, which: str) -> Callable[..., float]:
    def metric(y_true: Any, y_pred: Any, sample_weight: Any = None) -> float:
        counts = class_counts(y_true, y_pred, sample_weight=sample_weight)
        if counts.labels.size == 0 or not np.any(counts.support > 0):
            return 0.0
        order = np.argsort(counts.support)
        index = int(order[0] if which == "minority" else order[-1])
        return float(stat_values(counts, stat)[index])

    return metric


def _class_zero(stat: str) -> Callable[..., float]:
    def metric(y_true: Any, y_pred: Any, sample_weight: Any = None) -> float:
        counts = class_counts(y_true, y_pred, sample_weight=sample_weight)
        if counts.labels.size == 0:
            return 0.0
        return float(stat_values(counts, stat)[0])

    return metric


def _multilabel(stat: str, average: str) -> Callable[..., float]:
    def metric(y_true: Any, y_pred: Any, sample_weight: Any = None) -> float:
        if np.asarray(y_true).ndim != 2:
            raise ValueError("multilabel metric requires a 2-D indicator matrix")
        if average == "samples":
            return multilabel_samples(y_true, y_pred, stat)
        counts = class_counts(y_true, y_pred, sample_weight=sample_weight)
        return float(aggregate_stat(counts, stat, average))

    return metric


def subset_accuracy(y_true: Any, y_pred: Any) -> float:
    return accuracy(y_true, y_pred)


def multilabel_zero_one_loss(y_true: Any, y_pred: Any) -> float:
    return 1.0 - accuracy(y_true, y_pred)


# ---------------------------------------------------------------------------
# Catalog (100)
# ---------------------------------------------------------------------------
A = CAT.add

A("accuracy", "TP + TN over N", accuracy, tags=("basic",))
A("error_rate", "1 - accuracy", error_rate, higher_is_better=False)
A("balanced_accuracy", "mean per-class recall", balanced_accuracy)
A("balanced_error_rate", "1 - balanced accuracy", balanced_error_rate, higher_is_better=False)
A("prevalence", "actual positives over N", prevalence, tags=("diagnostic",))
A("prediction_bias", "predicted positives over N", prediction_bias, tags=("diagnostic",))
A("precision", "PP / (PP + FP) on the positive class", _make_stat("precision", "binary"))
A("recall", "TP / (TP + FN) on the positive class", _make_stat("recall", "binary"))
A("specificity", "TN / (TN + FP)", _make_stat("specificity", "binary"))
A("negative_predictive_value", "TN / (TN + FN)", _make_stat("npv", "binary"))
A("false_positive_rate", "FP / (FP + TN)", _make_stat("fpr", "binary"), higher_is_better=False)
A("false_negative_rate", "FN / (FN + TP)", _make_stat("fnr", "binary"), higher_is_better=False)
A(
    "false_discovery_rate",
    "FP / (FP + TP)",
    _make_stat("precision", "binary", complement=True),
    higher_is_better=False,
)
A(
    "false_omission_rate",
    "FN / (FN + TN)",
    _make_stat("npv", "binary", complement=True),
    higher_is_better=False,
)
A("f1_score", "2PR / (P + R)", _make_stat("f1", "binary"))
A("fbeta_0_25", "F-beta, beta = 0.25", _make_stat("f1", "binary", beta=0.25))
A("fbeta_0_5", "F-beta, beta = 0.5", _make_stat("f1", "binary", beta=0.5))
A("fbeta_1_5", "F-beta, beta = 1.5", _make_stat("f1", "binary", beta=1.5))
A("fbeta_2", "F-beta, beta = 2", _make_stat("f1", "binary", beta=2.0))
A("fbeta_3", "F-beta, beta = 3", _make_stat("f1", "binary", beta=3.0))
A("fbeta_4", "F-beta, beta = 4", _make_stat("f1", "binary", beta=4.0))
A("jaccard_score", "TP / (TP + FP + FN)", jaccard_score)
A("dice_score", "2TP / (2TP + FP + FN)", dice_score)
A("hamming_loss", "fraction of differing labels", hamming_loss, higher_is_better=False)
A("zero_one_loss", "fraction of imperfect samples", zero_one_loss, higher_is_better=False)
A("hamming_score", "1 - Hamming loss", hamming_score)
A("matthews_corrcoef", "correlation of truth and prediction", matthews_corrcoef)
A("cohens_kappa", "(Po - Pe) / (1 - Pe)", cohens_kappa)
A("youden_j", "recall + specificity - 1", youden_j)
A("informedness", "recall + specificity - 1", informedness)
A("markedness", "precision + NPV - 1", markedness)
A("threat_score", "TP / (TP + FP + FN)", threat_score, tags=("detection",))
A("fowlkes_mallows_index", "TP / sqrt((TP+FP)(TP+FN))", fowlkes_mallows_index)
A("geometric_mean_score", "geometric mean of per-class recall", geometric_mean_score)
A("dominance", "recall - false positive rate", dominance)
A("index_balanced_accuracy", "(1 + a(TPR-TNR)) TPR TNR", index_balanced_accuracy)
A("diagnostic_odds_ratio", "TP x TN / (FP x FN)", diagnostic_odds_ratio)
A("positive_likelihood_ratio", "recall / false positive rate", positive_likelihood_ratio)
A("negative_likelihood_ratio", "false negative rate / specificity", negative_likelihood_ratio)
A("class_imbalance_ratio", "largest class / smallest class", class_imbalance_ratio)
A("f1_minority_class", "F1 of the least populated class", _fixed("f1", "minority"))
A("f1_majority_class", "F1 of the most populated class", _fixed("f1", "majority"))
A("recall_minority_class", "recall of the least populated class", _fixed("recall", "minority"))
A("recall_majority_class", "recall of the most populated class", _fixed("recall", "majority"))
A(
    "precision_minority_class",
    "precision of the least populated class",
    _fixed("precision", "minority"),
)
A(
    "precision_majority_class",
    "precision of the most populated class",
    _fixed("precision", "majority"),
)
A("f1_class_0", "F1 of class 0", _class_zero("f1"))
A("precision_class_0", "precision of class 0", _class_zero("precision"))
A("recall_class_0", "recall of class 0", _class_zero("recall"))
A("specificity_class_0", "specificity of class 0", _class_zero("specificity"))
A("npv_class_0", "negative predictive value of class 0", _class_zero("npv"))

for _avg in ("micro", "macro", "weighted"):
    A(f"precision_{_avg}", f"{_avg} precision", _make_stat("precision", _avg))
    A(f"recall_{_avg}", f"{_avg} recall", _make_stat("recall", _avg))
    A(f"f1_{_avg}", f"{_avg} F1", _make_stat("f1", _avg))
    A(f"specificity_{_avg}", f"{_avg} specificity", _make_stat("specificity", _avg))
    A(f"npv_{_avg}", f"{_avg} negative predictive value", _make_stat("npv", _avg))
    A(
        f"false_positive_rate_{_avg}",
        f"{_avg} false positive rate",
        _make_stat("fpr", _avg),
        higher_is_better=False,
    )
    A(
        f"false_negative_rate_{_avg}",
        f"{_avg} false negative rate",
        _make_stat("fnr", _avg),
        higher_is_better=False,
    )
    A(f"jaccard_{_avg}", f"{_avg} Jaccard", _make_stat("jaccard", _avg))
    A(f"dice_{_avg}", f"{_avg} Dice", _make_stat("dice", _avg))

for _beta in (0.5, 2.0):
    _tag = str(_beta).replace(".", "_")
    for _avg in ("micro", "macro", "weighted"):
        A(
            f"fbeta_{_tag}_{_avg}",
            f"{_avg} F-beta with beta={_beta}",
            _make_stat("f1", _avg, beta=_beta),
        )

A("subset_accuracy", "fraction of exactly matching label sets", subset_accuracy, kind="multilabel")
A(
    "multilabel_zero_one_loss",
    "1 - subset accuracy",
    multilabel_zero_one_loss,
    kind="multilabel",
    higher_is_better=False,
)
A(
    "multilabel_hamming_loss",
    "fraction of differing indicator cells",
    hamming_loss,
    kind="multilabel",
    higher_is_better=False,
)
A(
    "multilabel_precision_micro",
    "micro precision over labels",
    _multilabel("precision", "micro"),
    kind="multilabel",
)
A(
    "multilabel_recall_micro",
    "micro recall over labels",
    _multilabel("recall", "micro"),
    kind="multilabel",
)
A("multilabel_f1_micro", "micro F1 over labels", _multilabel("f1", "micro"), kind="multilabel")
A(
    "multilabel_precision_macro",
    "macro precision over labels",
    _multilabel("precision", "macro"),
    kind="multilabel",
)
A(
    "multilabel_recall_macro",
    "macro recall over labels",
    _multilabel("recall", "macro"),
    kind="multilabel",
)
A("multilabel_f1_macro", "macro F1 over labels", _multilabel("f1", "macro"), kind="multilabel")
A(
    "multilabel_precision_weighted",
    "support-weighted precision over labels",
    _multilabel("precision", "weighted"),
    kind="multilabel",
)
A(
    "multilabel_recall_weighted",
    "support-weighted recall over labels",
    _multilabel("recall", "weighted"),
    kind="multilabel",
)
A(
    "multilabel_f1_weighted",
    "support-weighted F1 over labels",
    _multilabel("f1", "weighted"),
    kind="multilabel",
)
A(
    "multilabel_precision_samples",
    "per-sample precision over labels",
    _multilabel("precision", "samples"),
    kind="multilabel",
)
A(
    "multilabel_recall_samples",
    "per-sample recall over labels",
    _multilabel("recall", "samples"),
    kind="multilabel",
)
A(
    "multilabel_f1_samples",
    "per-sample F1 over labels",
    _multilabel("f1", "samples"),
    kind="multilabel",
)
A(
    "multilabel_jaccard_micro",
    "micro Jaccard over labels",
    _multilabel("jaccard", "micro"),
    kind="multilabel",
)
