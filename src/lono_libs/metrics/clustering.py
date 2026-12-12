"""Clustering metrics: 100 external, internal and stability measures.

Two input shapes are used:

* ``clusters`` - two label vectors (ground truth and predicted clusters) for
  external indices: Rand, adjusted Rand, purity, homogeneity, completeness,
  V-measure, Fowlkes-Mallows, NMI and pair-counting coefficients.
* ``features_labels`` - a feature matrix and one label vector for internal
  indices: silhouette, Davies-Bouldin, Calinski-Harabasz, Dunn, C-index,
  Xie-Beni, cluster sizes, radii and centroid geometry.

Noise points labelled ``-1`` are ignored by the internal indices.
"""

from __future__ import annotations

import math
from typing import Any, Tuple

import numpy as np

from .._utils import (
    entropy as _entropy,
)
from .._utils import (
    joint_entropy as _joint_entropy,
)
from .._utils import (
    mutual_information as _mutual_information,
)
from .._utils import (
    safe_div,
)
from ..registry import Category

CAT = Category("clustering", kind="clusters")
EPS = 1e-12


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _labels(y_true: Any, y_pred: Any) -> Tuple[np.ndarray, np.ndarray]:
    a = np.asarray(y_true).ravel()
    b = np.asarray(y_pred).ravel()
    if a.shape != b.shape:
        n = min(a.size, b.size)
        a, b = a[:n], b[:n]
    return a, b


def _features(y_true: Any, y_pred: Any) -> Tuple[np.ndarray, np.ndarray]:
    X = np.asarray(y_true, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    labels = np.asarray(y_pred).ravel()
    if labels.size != X.shape[0]:
        if labels.size == X.shape[0] * X.shape[1]:
            labels = labels[: X.shape[0]]
        else:
            n = min(labels.size, X.shape[0])
            X, labels = X[:n], labels[:n]
    mask = labels != -1
    return X[mask], labels[mask]


def _contingency(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    rows = np.unique(a)
    cols = np.unique(b)
    table = np.zeros((rows.size, cols.size), dtype=float)
    ri = np.searchsorted(rows, a)
    ci = np.searchsorted(cols, b)
    np.add.at(table, (ri, ci), 1.0)
    return table


def _comb2(n: float) -> float:
    return float(n * (n - 1.0) / 2.0)


def _pair_counts(
    a: np.ndarray, b: np.ndarray
) -> Tuple[float, float, float, float, float, float, float]:
    table = _contingency(a, b)
    n = float(a.size)
    total_pairs = _comb2(n)
    same_true = float(np.sum([_comb2(v) for v in table.sum(axis=1)]))
    same_pred = float(np.sum([_comb2(v) for v in table.sum(axis=0)]))
    joint = float(np.sum([_comb2(v) for v in table.ravel()]))
    tp = joint
    fn = same_true - joint
    fp = same_pred - joint
    tn = total_pairs - tp - fn - fp
    return tp, fp, fn, tn, same_true, same_pred, total_pairs


def _rand(a: np.ndarray, b: np.ndarray) -> float:
    tp, fp, fn, tn, _, _, _ = _pair_counts(a, b)
    return float(safe_div(tp + tn, tp + tn + fp + fn))


def _adjusted_rand(a: np.ndarray, b: np.ndarray) -> float:
    tp, fp, fn, tn, same_true, same_pred, total_pairs = _pair_counts(a, b)
    expected = safe_div(same_true * same_pred, total_pairs)
    maximum = 0.5 * (same_true + same_pred)
    return float(safe_div(tp - expected, maximum - expected))


def _nmi(a: np.ndarray, b: np.ndarray, kind: str = "arithmetic") -> float:
    mi = _mutual_information(a, b)
    ha = _entropy(a)
    hb = _entropy(b)
    if kind == "arithmetic":
        denom = ha + hb
        return float(safe_div(2.0 * mi, denom))
    if kind == "geometric":
        return float(safe_div(mi, math.sqrt(max(ha * hb, EPS))))
    if kind == "max":
        return float(safe_div(mi, max(ha, hb)))
    if kind == "min":
        return float(safe_div(mi, min(ha, hb)))
    return float(safe_div(mi, max(ha, hb)))


def _homogeneity(a: np.ndarray, b: np.ndarray) -> float:
    hc = _entropy(a)
    hck = _joint_entropy(a, b) - _entropy(b)
    return float(1.0 - safe_div(hck, hc))


def _completeness(a: np.ndarray, b: np.ndarray) -> float:
    hk = _entropy(b)
    hkc = _joint_entropy(a, b) - _entropy(a)
    return float(1.0 - safe_div(hkc, hk))


def _v_measure(a: np.ndarray, b: np.ndarray) -> float:
    h = _homogeneity(a, b)
    c = _completeness(a, b)
    return float(safe_div(2.0 * h * c, h + c))


def _purity(a: np.ndarray, b: np.ndarray) -> float:
    table = _contingency(b, a)
    return float(safe_div(np.sum(table.max(axis=1)), a.size))


def _greedy_mapping(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Map each predicted cluster to the true label with the largest overlap."""

    table = _contingency(b, a)
    mapping = np.empty(table.shape[0], dtype=int)
    for row in range(table.shape[0]):
        mapping[row] = int(np.argmax(table[row]))
    return mapping


def _matching_accuracy(a: np.ndarray, b: np.ndarray) -> float:
    mapping = _greedy_mapping(a, b)
    rows = np.searchsorted(np.unique(b), b)
    return float(np.mean(np.unique(a)[mapping[rows]] == a))


def _majority_baseline(a: np.ndarray, b: np.ndarray) -> float:
    _, counts = np.unique(a, return_counts=True)
    return float(counts.max() / max(a.size, 1))


def _silhouette(X: np.ndarray, labels: np.ndarray, metric: str = "euclidean") -> float:
    n = X.shape[0]
    unique = np.unique(labels)
    if unique.size < 2 or n < 2:
        return 0.0
    if metric == "euclidean":
        dist = np.sqrt(np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2))
    elif metric == "manhattan":
        dist = np.sum(np.abs(X[:, None, :] - X[None, :, :]), axis=2)
    elif metric == "cosine":
        norm = np.linalg.norm(X, axis=1)
        norm[norm == 0] = 1.0
        similarity = (X @ X.T) / np.outer(norm, norm)
        dist = 1.0 - similarity
        np.fill_diagonal(dist, 0.0)
    elif metric == "squared":
        dist = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2)
    else:
        raise ValueError(f"unknown metric {metric!r}")
    scores = []
    for i in range(n):
        own = labels == labels[i]
        own_count = int(own.sum())
        if own_count <= 1:
            scores.append(0.0)
            continue
        a = float(dist[i, own].sum() / (own_count - 1))
        b = float("inf")
        for label in unique:
            if label == labels[i]:
                continue
            other = labels == label
            b = min(b, float(dist[i, other].mean()))
        scores.append(float(safe_div(b - a, max(a, b))))
    return float(np.mean(scores))


def _centroids(X: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    unique = np.unique(labels)
    return np.array([X[labels == label].mean(axis=0) for label in unique]), unique


def _within_ss(X: np.ndarray, labels: np.ndarray) -> float:
    centroids, unique = _centroids(X, labels)
    value = 0.0
    for index, label in enumerate(unique):
        value += float(np.sum((X[labels == label] - centroids[index]) ** 2))
    return float(value)


def _between_ss(X: np.ndarray, labels: np.ndarray) -> float:
    centroids, unique = _centroids(X, labels)
    overall = X.mean(axis=0)
    value = 0.0
    for index, label in enumerate(unique):
        count = float(np.sum(labels == label))
        value += count * float(np.sum((centroids[index] - overall) ** 2))
    return float(value)


def _davies_bouldin(X: np.ndarray, labels: np.ndarray, metric: str = "euclidean") -> float:
    centroids, unique = _centroids(X, labels)
    k = unique.size
    if k < 2:
        return 0.0
    if metric == "euclidean":
        centroid_dist = np.sqrt(
            np.sum((centroids[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        )
    elif metric == "manhattan":
        centroid_dist = np.sum(np.abs(centroids[:, None, :] - centroids[None, :, :]), axis=2)
    else:
        norm = np.linalg.norm(centroids, axis=1)
        norm[norm == 0] = 1.0
        centroid_dist = 1.0 - (centroids @ centroids.T) / np.outer(norm, norm)
    spread = np.array(
        [
            float(np.mean(np.sqrt(np.sum((X[labels == label] - centroids[i]) ** 2, axis=1))))
            if metric != "manhattan"
            else float(np.mean(np.sum(np.abs(X[labels == label] - centroids[i]), axis=1)))
            for i, label in enumerate(unique)
        ]
    )
    values = []
    for i in range(k):
        ratios = [
            safe_div(spread[i] + spread[j], centroid_dist[i, j])
            for j in range(k)
            if j != i and centroid_dist[i, j] > 0
        ]
        values.append(max(ratios) if ratios else 0.0)
    return float(np.mean(values))


def _calinski_harabasz(X: np.ndarray, labels: np.ndarray) -> float:
    k = np.unique(labels).size
    n = X.shape[0]
    if k < 2 or n <= k:
        return 0.0
    between = _between_ss(X, labels)
    within = _within_ss(X, labels)
    return float(safe_div(between / (k - 1.0), within / (n - k)))


def _pairwise(X: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    if metric == "manhattan":
        return np.sum(np.abs(X[:, None, :] - X[None, :, :]), axis=2)
    return np.sqrt(np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2))


def _dunn(X: np.ndarray, labels: np.ndarray) -> float:
    dist = _pairwise(X)
    unique = np.unique(labels)
    if unique.size < 2:
        return 0.0
    intra = []
    for label in unique:
        mask = labels == label
        if int(mask.sum()) > 1:
            intra.append(float(np.max(dist[np.ix_(mask, mask)])))
        else:
            intra.append(0.0)
    inter = []
    for i, left in enumerate(unique):
        for right in unique[i + 1 :]:
            ml = labels == left
            mr = labels == right
            inter.append(float(np.min(dist[np.ix_(ml, mr)])))
    return float(safe_div(min(inter) if inter else 0.0, max(intra) if intra else 0.0))


def _c_index(X: np.ndarray, labels: np.ndarray) -> float:
    dist = _pairwise(X)
    n = X.shape[0]
    within = []
    for i in range(n):
        for j in range(i + 1, n):
            if labels[i] == labels[j]:
                within.append(dist[i, j])
    if not within:
        return 0.0
    all_dist = dist[np.triu_indices(n, k=1)]
    count = len(within)
    low = float(np.sum(np.sort(all_dist)[:count]))
    high = float(np.sum(np.sort(all_dist)[-count:]))
    return float(safe_div(float(np.sum(within)) - low, high - low))


def _xie_beni(X: np.ndarray, labels: np.ndarray) -> float:
    within = _within_ss(X, labels)
    centroids, unique = _centroids(X, labels)
    if unique.size < 2:
        return 0.0
    dist = np.sum((centroids[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    dist[np.eye(unique.size, dtype=bool)] = np.inf
    return float(safe_div(within, X.shape[0] * np.min(dist)))


def _radii(X: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    centroids, unique = _centroids(X, labels)
    radii = []
    for index, label in enumerate(unique):
        radii.append(
            float(np.mean(np.sqrt(np.sum((X[labels == label] - centroids[index]) ** 2, axis=1))))
        )
    return np.array(radii), centroids, unique


def _cluster_sizes(labels: np.ndarray) -> np.ndarray:
    _, counts = np.unique(labels, return_counts=True)
    return counts.astype(float)


def _intra_distances(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    dist = _pairwise(X)
    values = []
    for i in range(X.shape[0]):
        for j in range(i + 1, X.shape[0]):
            if labels[i] == labels[j]:
                values.append(dist[i, j])
    return np.array(values) if values else np.array([0.0])


def _inter_distances(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    dist = _pairwise(X)
    values = []
    for i in range(X.shape[0]):
        for j in range(i + 1, X.shape[0]):
            if labels[i] != labels[j]:
                values.append(dist[i, j])
    return np.array(values) if values else np.array([0.0])


# ---------------------------------------------------------------------------
# External catalog
# ---------------------------------------------------------------------------
C = CAT.add

C("rand_index", "fraction of pairs ordered consistently", lambda a, b: _rand(*_labels(a, b)))
C("adjusted_rand_index", "chance-adjusted Rand index", lambda a, b: _adjusted_rand(*_labels(a, b)))
C(
    "pair_tp",
    "true-positive pairs",
    lambda a, b: _pair_counts(*_labels(a, b))[0],
    higher_is_better=False,
)
C(
    "pair_fp",
    "false-positive pairs",
    lambda a, b: _pair_counts(*_labels(a, b))[1],
    higher_is_better=False,
)
C(
    "pair_fn",
    "false-negative pairs",
    lambda a, b: _pair_counts(*_labels(a, b))[2],
    higher_is_better=False,
)
C("pair_tn", "true-negative pairs", lambda a, b: _pair_counts(*_labels(a, b))[3])
C("purity_score", "cluster purity", lambda a, b: _purity(*_labels(a, b)))
C(
    "cluster_accuracy_greedy",
    "accuracy after greedy label matching",
    lambda a, b: _matching_accuracy(*_labels(a, b)),
)
C("homogeneity_score", "1 - H(C | K) / H(C)", lambda a, b: _homogeneity(*_labels(a, b)))
C("completeness_score", "1 - H(K | C) / H(K)", lambda a, b: _completeness(*_labels(a, b)))
C(
    "v_measure_score",
    "harmonic mean of homogeneity and completeness",
    lambda a, b: _v_measure(*_labels(a, b)),
)
C(
    "fowlkes_mallows_score",
    "geometric mean of pair precision and recall",
    lambda a, b: math.sqrt(
        max(
            safe_div(
                _pair_counts(*_labels(a, b))[0],
                _pair_counts(*_labels(a, b))[0] + _pair_counts(*_labels(a, b))[1],
            )
            * safe_div(
                _pair_counts(*_labels(a, b))[0],
                _pair_counts(*_labels(a, b))[0] + _pair_counts(*_labels(a, b))[2],
            ),
            0.0,
        )
    ),
)
C("cluster_nmi", "normalised mutual information", lambda a, b: _nmi(*_labels(a, b), "max"))
C(
    "cluster_nmi_arithmetic",
    "arithmetic-mean normalised MI",
    lambda a, b: _nmi(*_labels(a, b), "arithmetic"),
)
C(
    "cluster_nmi_geometric",
    "geometric-mean normalised MI",
    lambda a, b: _nmi(*_labels(a, b), "geometric"),
)
C("cluster_nmi_max", "max-normalised MI", lambda a, b: _nmi(*_labels(a, b), "max"))
C("cluster_nmi_min", "min-normalised MI", lambda a, b: _nmi(*_labels(a, b), "min"))
C(
    "adjusted_mutual_information_clusters",
    "chance-adjusted mutual information",
    lambda a, b: _ami(*_labels(a, b)),
)
C(
    "cluster_vi",
    "variation of information",
    lambda a, b: _vi(*_labels(a, b)),
    higher_is_better=False,
)
C(
    "cluster_mutual_information",
    "mutual information between clusters and labels",
    lambda a, b: _mi_clusters(*_labels(a, b)),
)
C(
    "cluster_entropy_true",
    "entropy of the ground-truth labels",
    lambda a, b: _entropy(_labels(a, b)[0]),
)
C(
    "cluster_entropy_pred",
    "entropy of the predicted labels",
    lambda a, b: _entropy(_labels(a, b)[1]),
)
C("cluster_jaccard_pairs", "pair Jaccard index", lambda a, b: _pair_jaccard(*_labels(a, b)))
C("cluster_dice_pairs", "pair Dice index", lambda a, b: _pair_dice(*_labels(a, b)))
C(
    "cluster_precision_greedy",
    "pair precision of the matched labelling",
    lambda a, b: _matched_prf(*_labels(a, b))[0],
)
C(
    "cluster_recall_greedy",
    "pair recall of the matched labelling",
    lambda a, b: _matched_prf(*_labels(a, b))[1],
)
C(
    "cluster_f1_greedy",
    "pair F1 of the matched labelling",
    lambda a, b: _matched_prf(*_labels(a, b))[2],
)
C(
    "cluster_majority_baseline",
    "accuracy of always predicting the majority class",
    lambda a, b: _majority_baseline(*_labels(a, b)),
)
C(
    "cluster_entropy_conditional",
    "H(labels | clusters)",
    lambda a, b: _joint_entropy(*_labels(a, b)) - _entropy(_labels(a, b)[1]),
    higher_is_better=False,
)
C(
    "cluster_information_gain",
    "H(labels) - H(labels | clusters)",
    lambda a, b: (
        _entropy(_labels(a, b)[0]) - (_joint_entropy(*_labels(a, b)) - _entropy(_labels(a, b)[1]))
    ),
)
C(
    "cluster_uncertainty_coefficient",
    "information gain divided by H(labels)",
    lambda a, b: safe_div(
        _entropy(_labels(a, b)[0]) - (_joint_entropy(*_labels(a, b)) - _entropy(_labels(a, b)[1])),
        _entropy(_labels(a, b)[0]),
    ),
)
C(
    "cluster_lambda",
    "Goodman-Kruskal lambda between labellings",
    lambda a, b: _lambda_clusters(*_labels(a, b)),
)
C(
    "cluster_contingency_chi2",
    "chi-square statistic of the contingency table",
    lambda a, b: _chi2_clusters(*_labels(a, b)),
    higher_is_better=False,
)
C(
    "cluster_cramers_v",
    "Cramer's V of the contingency table",
    lambda a, b: _cramers_clusters(*_labels(a, b)),
)

# ---------------------------------------------------------------------------
# Internal catalog
# ---------------------------------------------------------------------------
F = Category("clustering", kind="features_labels").add
F(
    "silhouette_score",
    "mean silhouette with Euclidean distance",
    lambda X, lab: _silhouette(*_features(X, lab), "euclidean"),
)
F(
    "silhouette_manhattan",
    "mean silhouette with Manhattan distance",
    lambda X, lab: _silhouette(*_features(X, lab), "manhattan"),
)
F(
    "silhouette_cosine",
    "mean silhouette with cosine distance",
    lambda X, lab: _silhouette(*_features(X, lab), "cosine"),
)
F(
    "silhouette_squared",
    "mean silhouette with squared Euclidean distance",
    lambda X, lab: _silhouette(*_features(X, lab), "squared"),
)
F(
    "davies_bouldin_score",
    "Davies-Bouldin index with Euclidean centroids",
    lambda X, lab: _davies_bouldin(*_features(X, lab), "euclidean"),
    higher_is_better=False,
)
F(
    "davies_bouldin_manhattan",
    "Davies-Bouldin index with Manhattan centroids",
    lambda X, lab: _davies_bouldin(*_features(X, lab), "manhattan"),
    higher_is_better=False,
)
F(
    "davies_bouldin_cosine",
    "Davies-Bouldin index with cosine centroids",
    lambda X, lab: _davies_bouldin(*_features(X, lab), "cosine"),
    higher_is_better=False,
)
F(
    "calinski_harabasz_score",
    "between/within variance ratio",
    lambda X, lab: _calinski_harabasz(*_features(X, lab)),
)
F(
    "inertia",
    "sum of squared distances to centroids",
    lambda X, lab: _within_ss(*_features(X, lab)),
    higher_is_better=False,
)
F(
    "within_cluster_ss",
    "within-cluster sum of squares",
    lambda X, lab: _within_ss(*_features(X, lab)),
    higher_is_better=False,
)
F(
    "between_cluster_ss",
    "between-cluster sum of squares",
    lambda X, lab: _between_ss(*_features(X, lab)),
)
F(
    "total_ss",
    "total sum of squares",
    lambda X, lab: float(np.sum((_features(X, lab)[0] - _features(X, lab)[0].mean(axis=0)) ** 2)),
)
F(
    "explained_variance",
    "between-cluster share of total variance",
    lambda X, lab: safe_div(
        _between_ss(*_features(X, lab)),
        _between_ss(*_features(X, lab)) + _within_ss(*_features(X, lab)),
    ),
)
F(
    "dunn_index",
    "minimum inter-cluster distance over maximum diameter",
    lambda X, lab: _dunn(*_features(X, lab)),
)
F(
    "c_index",
    "C-index of clustering compactness",
    lambda X, lab: _c_index(*_features(X, lab)),
    higher_is_better=False,
)
F(
    "xie_beni_index",
    "Xie-Beni compactness index",
    lambda X, lab: _xie_beni(*_features(X, lab)),
    higher_is_better=False,
)
F(
    "ball_hall_index",
    "within-cluster sum of squares per cluster",
    lambda X, lab: safe_div(_within_ss(*_features(X, lab)), np.unique(_features(X, lab)[1]).size),
    higher_is_better=False,
)
F(
    "hartigan_index",
    "log of the between/within ratio",
    lambda X, lab: math.log(
        max(safe_div(_between_ss(*_features(X, lab)), _within_ss(*_features(X, lab))), EPS)
    ),
)
F(
    "trace_w",
    "trace of the within-cluster scatter matrix",
    lambda X, lab: _within_ss(*_features(X, lab)),
    higher_is_better=False,
)
F(
    "trace_b",
    "trace of the between-cluster scatter matrix",
    lambda X, lab: _between_ss(*_features(X, lab)),
)
F(
    "cluster_balance",
    "smallest cluster size divided by the largest",
    lambda X, lab: _balance(*_features(X, lab)),
)
F(
    "largest_cluster_fraction",
    "share of points in the largest cluster",
    lambda X, lab: _size_stat(*_features(X, lab), "max_frac"),
    higher_is_better=False,
)
F(
    "smallest_cluster_fraction",
    "share of points in the smallest cluster",
    lambda X, lab: _size_stat(*_features(X, lab), "min_frac"),
)
F(
    "noise_fraction",
    "share of points labelled -1",
    lambda X, lab: _noise_fraction(X, lab),
    higher_is_better=False,
)
F(
    "singleton_fraction",
    "share of clusters containing a single point",
    lambda X, lab: _singleton_fraction(*_features(X, lab)),
    higher_is_better=False,
)
F(
    "cluster_size_entropy",
    "entropy of the cluster-size distribution",
    lambda X, lab: _entropy(_repeat_labels(_cluster_sizes(_features(X, lab)[1]))),
)
F(
    "cluster_size_std",
    "standard deviation of cluster sizes",
    lambda X, lab: (
        float(np.std(_cluster_sizes(_features(X, lab)[1]), ddof=1))
        if np.unique(_features(X, lab)[1]).size > 1
        else 0.0
    ),
    higher_is_better=False,
)
F(
    "cluster_size_mean",
    "mean cluster size",
    lambda X, lab: float(np.mean(_cluster_sizes(_features(X, lab)[1]))),
)
F(
    "cluster_size_median",
    "median cluster size",
    lambda X, lab: float(np.median(_cluster_sizes(_features(X, lab)[1]))),
)
F(
    "cluster_size_max",
    "largest cluster size",
    lambda X, lab: float(np.max(_cluster_sizes(_features(X, lab)[1]))),
    higher_is_better=False,
)
F(
    "cluster_size_min",
    "smallest cluster size",
    lambda X, lab: float(np.min(_cluster_sizes(_features(X, lab)[1]))),
)
F(
    "n_clusters",
    "number of distinct clusters",
    lambda X, lab: float(np.unique(_features(X, lab)[1]).size),
)
F(
    "n_non_singleton_clusters",
    "number of clusters with at least two points",
    lambda X, lab: _non_singleton(*_features(X, lab)),
)
F(
    "within_distance_mean",
    "mean pairwise distance inside clusters",
    lambda X, lab: float(np.mean(_intra_distances(*_features(X, lab)))),
    higher_is_better=False,
)
F(
    "within_distance_median",
    "median pairwise distance inside clusters",
    lambda X, lab: float(np.median(_intra_distances(*_features(X, lab)))),
    higher_is_better=False,
)
F(
    "within_distance_max",
    "largest pairwise distance inside a cluster",
    lambda X, lab: float(np.max(_intra_distances(*_features(X, lab)))),
    higher_is_better=False,
)
F(
    "between_distance_mean",
    "mean pairwise distance between clusters",
    lambda X, lab: float(np.mean(_inter_distances(*_features(X, lab)))),
)
F(
    "between_distance_min",
    "smallest pairwise distance between clusters",
    lambda X, lab: float(np.min(_inter_distances(*_features(X, lab)))),
)
F(
    "between_distance_max",
    "largest pairwise distance between clusters",
    lambda X, lab: float(np.max(_inter_distances(*_features(X, lab)))),
)
F(
    "intra_inter_ratio",
    "within-cluster distance divided by between-cluster distance",
    lambda X, lab: safe_div(
        float(np.mean(_intra_distances(*_features(X, lab)))),
        float(np.mean(_inter_distances(*_features(X, lab)))),
    ),
    higher_is_better=False,
)
F(
    "mean_centroid_distance",
    "mean pairwise centroid distance",
    lambda X, lab: _centroid_stat(*_features(X, lab), "mean"),
)
F(
    "min_centroid_distance",
    "smallest centroid distance",
    lambda X, lab: _centroid_stat(*_features(X, lab), "min"),
)
F(
    "max_centroid_distance",
    "largest centroid distance",
    lambda X, lab: _centroid_stat(*_features(X, lab), "max"),
)
F(
    "centroid_distance_std",
    "standard deviation of centroid distances",
    lambda X, lab: _centroid_stat(*_features(X, lab), "std"),
)
F(
    "centroid_spread",
    "mean distance of centroids to the global centroid",
    lambda X, lab: _centroid_spread(*_features(X, lab)),
)
F(
    "mean_radius",
    "mean cluster radius",
    lambda X, lab: float(np.mean(_radii(*_features(X, lab))[0])),
    higher_is_better=False,
)
F(
    "max_radius",
    "largest cluster radius",
    lambda X, lab: float(np.max(_radii(*_features(X, lab))[0])),
    higher_is_better=False,
)
F(
    "radius_std",
    "standard deviation of cluster radii",
    lambda X, lab: (
        float(np.std(_radii(*_features(X, lab))[0], ddof=1))
        if np.unique(_features(X, lab)[1]).size > 1
        else 0.0
    ),
    higher_is_better=False,
)
F(
    "gap_statistic",
    "between variance share weighted by log(k)",
    lambda X, lab: _gap(*_features(X, lab)),
)
F(
    "bic_score",
    "Gaussian BIC of the k-means solution",
    lambda X, lab: _bic(*_features(X, lab)),
    higher_is_better=False,
)
F(
    "aic_score",
    "Gaussian AIC of the k-means solution",
    lambda X, lab: _aic(*_features(X, lab)),
    higher_is_better=False,
)
F(
    "separation_index",
    "smallest centroid distance over largest radius",
    lambda X, lab: _separation(*_features(X, lab)),
)
F(
    "cluster_density",
    "points per unit of squared cluster radius",
    lambda X, lab: _density(*_features(X, lab)),
)
F(
    "mean_nearest_cluster_distance",
    "mean distance to the nearest other centroid",
    lambda X, lab: _nearest(*_features(X, lab), "mean"),
)
F(
    "min_nearest_cluster_distance",
    "smallest distance to another centroid",
    lambda X, lab: _nearest(*_features(X, lab), "min"),
)
F(
    "cluster_compactness",
    "mean within-cluster distance over overall spread",
    lambda X, lab: _compactness(*_features(X, lab)),
)
F(
    "cluster_separation_ratio",
    "mean between-cluster distance over mean within-cluster distance",
    lambda X, lab: safe_div(
        float(np.mean(_inter_distances(*_features(X, lab)))),
        float(np.mean(_intra_distances(*_features(X, lab)))),
    ),
)
F(
    "centroid_norm_mean",
    "mean Euclidean norm of the centroids",
    lambda X, lab: float(np.mean(np.linalg.norm(_centroids(*_features(X, lab))[0], axis=1))),
)
F(
    "centroid_norm_std",
    "spread of centroid norms",
    lambda X, lab: (
        float(np.std(np.linalg.norm(_centroids(*_features(X, lab))[0], axis=1), ddof=1))
        if np.unique(_features(X, lab)[1]).size > 1
        else 0.0
    ),
)
F(
    "point_centroid_distance_mean",
    "mean point-to-centroid distance",
    lambda X, lab: _point_centroid(*_features(X, lab), "mean"),
    higher_is_better=False,
)
F(
    "point_centroid_distance_max",
    "largest point-to-centroid distance",
    lambda X, lab: _point_centroid(*_features(X, lab), "max"),
    higher_is_better=False,
)
F(
    "silhouette_median",
    "median silhouette value",
    lambda X, lab: _silhouette_samples(*_features(X, lab), "median"),
)
F(
    "silhouette_min",
    "smallest silhouette value",
    lambda X, lab: _silhouette_samples(*_features(X, lab), "min"),
)
F(
    "silhouette_max",
    "largest silhouette value",
    lambda X, lab: _silhouette_samples(*_features(X, lab), "max"),
)
F(
    "cluster_entropy_ratio",
    "entropy of cluster sizes over log(k)",
    lambda X, lab: safe_div(
        _entropy(_repeat_labels(_cluster_sizes(_features(X, lab)[1]))),
        math.log2(max(np.unique(_features(X, lab)[1]).size, 2)),
    ),
)
F(
    "cluster_cohesion",
    "1 - within-cluster sum of squares / total sum of squares",
    lambda X, lab: (
        1.0
        - safe_div(
            _within_ss(*_features(X, lab)),
            float(np.sum((_features(X, lab)[0] - _features(X, lab)[0].mean(axis=0)) ** 2)),
        )
    ),
)


# ---------------------------------------------------------------------------
# Internal helpers used by the catalog
# ---------------------------------------------------------------------------
def _ami(a: np.ndarray, b: np.ndarray) -> float:
    mi = _mutual_information(a, b)
    ha = _entropy(a)
    hb = _entropy(b)
    kx = np.unique(a).size
    ky = np.unique(b).size
    expected = (kx - 1) * (ky - 1) / (2.0 * max(a.size, 1) * math.log(2.0))
    return float(safe_div(mi - expected, max(max(ha, hb) - expected, EPS)))


def _vi(a: np.ndarray, b: np.ndarray) -> float:
    return float(max(_entropy(a) + _entropy(b) - 2.0 * _mutual_information(a, b), 0.0))


def _mi_clusters(a: np.ndarray, b: np.ndarray) -> float:
    return float(_mutual_information(a, b))


def _pair_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    tp, fp, fn, tn, _, _, _ = _pair_counts(a, b)
    return float(safe_div(tp, tp + fp + fn))


def _pair_dice(a: np.ndarray, b: np.ndarray) -> float:
    tp, fp, fn, tn, _, _, _ = _pair_counts(a, b)
    return float(safe_div(2.0 * tp, 2.0 * tp + fp + fn))


def _matched_prf(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
    # Pair precision and recall of the greedily matched labelling.  The earlier
    # version counted agreeing points and then set fp = fn = the disagreements,
    # so precision and recall were the same number by construction - it was
    # returning point accuracy three times, never the pair figures the
    # descriptions promise.
    mapping = _greedy_mapping(a, b)
    predicted = np.unique(a)[mapping[np.searchsorted(np.unique(b), b)]]
    tp = fp = fn = 0.0
    for i in range(a.size - 1):
        same_true = a[i + 1 :] == a[i]
        same_pred = predicted[i + 1 :] == predicted[i]
        tp += float(np.sum(same_true & same_pred))
        fp += float(np.sum(~same_true & same_pred))
        fn += float(np.sum(same_true & ~same_pred))
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2.0 * precision * recall, precision + recall)
    return float(precision), float(recall), float(f1)


def _lambda_clusters(a: np.ndarray, b: np.ndarray) -> float:
    _, counts = np.unique(a, return_counts=True)
    base = a.size - counts.max()
    error = 0.0
    for value in np.unique(b):
        sub = a[b == value]
        _, sub_counts = np.unique(sub, return_counts=True)
        error += sub.size - sub_counts.max()
    return float(safe_div(base - error, base))


def _chi2_clusters(a: np.ndarray, b: np.ndarray) -> float:
    table = _contingency(a, b)
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / max(table.sum(), 1.0)
    return float(np.sum((table - expected) ** 2 / np.maximum(expected, EPS)))


def _cramers_clusters(a: np.ndarray, b: np.ndarray) -> float:
    table = _contingency(a, b)
    chi2 = _chi2_clusters(a, b)
    n = table.sum()
    k = min(table.shape) - 1
    return float(math.sqrt(safe_div(chi2, n * max(k, 1))))


def _balance(X: np.ndarray, labels: np.ndarray) -> float:
    sizes = _cluster_sizes(labels)
    return float(safe_div(sizes.min(), sizes.max()))


def _size_stat(X: np.ndarray, labels: np.ndarray, kind: str) -> float:
    sizes = _cluster_sizes(labels)
    n = max(sizes.sum(), 1.0)
    if kind == "max_frac":
        return float(sizes.max() / n)
    return float(sizes.min() / n)


def _noise_fraction(X: np.ndarray, labels: Any) -> float:
    arr = np.asarray(labels).ravel()
    return float(np.mean(arr == -1))


def _singleton_fraction(X: np.ndarray, labels: np.ndarray) -> float:
    sizes = _cluster_sizes(labels)
    return float(np.mean(sizes == 1))


def _repeat_labels(counts: np.ndarray) -> np.ndarray:
    return np.repeat(np.arange(counts.size), counts.astype(int))


def _non_singleton(X: np.ndarray, labels: np.ndarray) -> float:
    return float(np.sum(_cluster_sizes(labels) > 1))


def _centroid_stat(X: np.ndarray, labels: np.ndarray, kind: str) -> float:
    centroids, unique = _centroids(X, labels)
    if unique.size < 2:
        return 0.0
    dist = np.sqrt(np.sum((centroids[:, None, :] - centroids[None, :, :]) ** 2, axis=2))
    values = dist[np.triu_indices(unique.size, k=1)]
    if kind == "mean":
        return float(np.mean(values))
    if kind == "min":
        return float(np.min(values))
    if kind == "max":
        return float(np.max(values))
    return float(np.std(values, ddof=1)) if values.size > 1 else 0.0


def _centroid_spread(X: np.ndarray, labels: np.ndarray) -> float:
    centroids, _ = _centroids(X, labels)
    overall = X.mean(axis=0)
    return float(np.mean(np.sqrt(np.sum((centroids - overall) ** 2, axis=1))))


def _gap(X: np.ndarray, labels: np.ndarray) -> float:
    k = max(np.unique(labels).size, 2)
    return float(
        safe_div(_between_ss(X, labels), _between_ss(X, labels) + _within_ss(X, labels))
        * math.log(k)
    )


def _bic(X: np.ndarray, labels: np.ndarray) -> float:
    n = X.shape[0]
    k = np.unique(labels).size
    within = _within_ss(X, labels)
    return float(n * math.log(max(within / max(n, 1), EPS)) + k * math.log(max(n, 2)))


def _aic(X: np.ndarray, labels: np.ndarray) -> float:
    n = X.shape[0]
    k = np.unique(labels).size
    within = _within_ss(X, labels)
    return float(n * math.log(max(within / max(n, 1), EPS)) + 2.0 * k)


def _separation(X: np.ndarray, labels: np.ndarray) -> float:
    centroids, unique = _centroids(X, labels)
    if unique.size < 2:
        return 0.0
    radii, _, _ = _radii(X, labels)
    dist = np.sqrt(np.sum((centroids[:, None, :] - centroids[None, :, :]) ** 2, axis=2))
    dist[np.eye(unique.size, dtype=bool)] = np.inf
    return float(safe_div(np.min(dist), np.max(radii)))


def _density(X: np.ndarray, labels: np.ndarray) -> float:
    radii, _, _ = _radii(X, labels)
    return float(safe_div(X.shape[0], np.unique(labels).size * max(np.mean(radii) ** 2, EPS)))


def _nearest(X: np.ndarray, labels: np.ndarray, kind: str) -> float:
    centroids, unique = _centroids(X, labels)
    if unique.size < 2:
        return 0.0
    dist = np.sqrt(np.sum((centroids[:, None, :] - centroids[None, :, :]) ** 2, axis=2))
    dist[np.eye(unique.size, dtype=bool)] = np.inf
    nearest = dist.min(axis=1)
    return float(np.mean(nearest) if kind == "mean" else np.min(nearest))


def _compactness(X: np.ndarray, labels: np.ndarray) -> float:
    spread = float(np.mean(np.sqrt(np.sum((X - X.mean(axis=0)) ** 2, axis=1))))
    return float(safe_div(float(np.mean(_intra_distances(X, labels))), spread))


def _point_centroid(X: np.ndarray, labels: np.ndarray, kind: str) -> float:
    centroids, unique = _centroids(X, labels)
    distances = np.array(
        [
            float(np.mean(np.sqrt(np.sum((X[labels == label] - centroids[i]) ** 2, axis=1))))
            for i, label in enumerate(unique)
        ]
    )
    return float(np.mean(distances) if kind == "mean" else np.max(distances))


def _silhouette_samples(X: np.ndarray, labels: np.ndarray, kind: str) -> float:
    n = X.shape[0]
    unique = np.unique(labels)
    if unique.size < 2 or n < 2:
        return 0.0
    dist = np.sqrt(np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2))
    scores = []
    for i in range(n):
        own = labels == labels[i]
        if own.sum() <= 1:
            continue
        a = float(dist[i, own].sum() / (own.sum() - 1))
        b = min(float(dist[i, labels == label].mean()) for label in unique if label != labels[i])
        scores.append(float(safe_div(b - a, max(a, b))))
    if not scores:
        return 0.0
    values = np.array(scores)
    if kind == "median":
        return float(np.median(values))
    if kind == "min":
        return float(np.min(values))
    return float(np.max(values))
