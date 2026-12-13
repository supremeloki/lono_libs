"""Independent reference implementations for the metric catalogue.

Every entry pairs a metric name with a function written against NumPy, SciPy or
scikit-learn - never against LONO's own code - plus the input kind its fixture
provides.  ``tests/test_reference_values.py`` asserts that each entry agrees with
the library to 1e-7.  The formulas are spelled out here instead of imported from
``lono_libs`` so that a copy-paste regression cannot pass on both sides.

Conventions that differ from the obvious library call are stated inline, for
example ``brier_score`` sums over classes before averaging over samples.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
from scipy import optimize, stats
from scipy.spatial import distance as ssd
from sklearn import metrics as skm
from sklearn.preprocessing import label_binarize


def ent(counts, base=2.0):
    p = np.asarray(counts, dtype=float)
    p = p / p.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / math.log(base))


def hist(a, b):
    a = np.abs(np.asarray(a, dtype=float))
    b = np.abs(np.asarray(b, dtype=float))
    return a / a.sum(), b / b.sum()


def joint_counts(a, b):
    ua = {v: i for i, v in enumerate(sorted(set(a)))}
    ub = {v: i for i, v in enumerate(sorted(set(b)))}
    m = np.zeros((len(ua), len(ub)))
    for x, y in zip(a, b):
        m[ua[x], ub[y]] += 1
    return m


def mi(a, b, base=2.0):
    m = joint_counts(a, b)
    total = m.sum()
    pa = m.sum(axis=1) / total
    pb = m.sum(axis=0) / total
    pab = m / total
    out = 0.0
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if pab[i, j] > 0:
                out += pab[i, j] * math.log(pab[i, j] / (pa[i] * pb[j]))
    return out / math.log(base)


def cm_binary(yt, yp):
    tp = int(((yt == 1) & (yp == 1)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    return tp, tn, fp, fn


def per_class(yt, yp, label):
    tp = int(((yt == label) & (yp == label)).sum())
    fp = int(((yt != label) & (yp == label)).sum())
    fn = int(((yt == label) & (yp != label)).sum())
    tn = int(((yt != label) & (yp != label)).sum())
    return tp, tn, fp, fn


def lev(a, b):
    d = np.zeros((len(a) + 1, len(b) + 1), dtype=int)
    d[:, 0] = range(len(a) + 1)
    d[0, :] = range(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i, j] = min(
                d[i - 1, j] + 1,
                d[i, j - 1] + 1,
                d[i - 1, j - 1] + (a[i - 1] != b[j - 1]),
            )
    return int(d[-1, -1])


def rank(x):
    return stats.rankdata(x)


def probs_of(values):
    vals, counts = np.unique(values, return_counts=True)
    return {v: c / counts.sum() for v, c in zip(vals, counts)}


def cross_ent(a, b):
    pa, pb = probs_of(a), probs_of(b)
    return float(-sum(p * math.log2(pb.get(v, 1e-15)) for v, p in pa.items()))


def kl(a, b):
    return float(cross_ent(a, b) - ent(np.unique(a, return_counts=True)[1]))


def js(a, b):
    pa, pb = probs_of(a), probs_of(b)
    keys = set(pa) | set(pb)
    m = {k: 0.5 * pa.get(k, 0.0) + 0.5 * pb.get(k, 0.0) for k in keys}
    out = 0.0
    for p_ in (pa, pb):
        for k, v in p_.items():
            if v > 0:
                out += 0.5 * v * math.log2(v / m[k])
    return float(out)


CHECKS = []


def add(name, kind, ref):
    CHECKS.append((name, kind, ref))


def huber(y, p, delta=1.0):
    e = np.abs(y - p)
    return float(np.mean(np.where(e <= delta, 0.5 * e**2, delta * (e - 0.5 * delta))))


# ---------------------------------------------------------------- regression
add("mae", "continuous", lambda y, p: skm.mean_absolute_error(y, p))
add("mse", "continuous", lambda y, p: skm.mean_squared_error(y, p))
add("rmse", "continuous", lambda y, p: float(np.sqrt(skm.mean_squared_error(y, p))))
add("r2_score", "continuous", lambda y, p: skm.r2_score(y, p))
add("mape", "continuous", lambda y, p: skm.mean_absolute_percentage_error(y, p))
add("msle", "continuous", lambda y, p: skm.mean_squared_log_error(y, p))
add("rmsle", "continuous", lambda y, p: float(np.sqrt(skm.mean_squared_log_error(y, p))))
add("max_error", "continuous", lambda y, p: skm.max_error(y, p))
add("median_absolute_error", "continuous", lambda y, p: skm.median_absolute_error(y, p))
add("explained_variance_score", "continuous", lambda y, p: skm.explained_variance_score(y, p))
add("mean_bias_error", "continuous", lambda y, p: float(np.mean(p - y)))
add("poisson_deviance", "continuous", lambda y, p: skm.mean_poisson_deviance(y, p))
add("gamma_deviance", "continuous", lambda y, p: skm.mean_gamma_deviance(y, p))
add("tweedie_deviance", "continuous", lambda y, p: skm.mean_tweedie_deviance(y, p, power=1.5))
add("tweedie_deviance_p0_0", "continuous", lambda y, p: skm.mean_tweedie_deviance(y, p, power=0.0))
add("tweedie_deviance_p1_0", "continuous", lambda y, p: skm.mean_tweedie_deviance(y, p, power=1.0))
add("tweedie_deviance_p2_5", "continuous", lambda y, p: skm.mean_tweedie_deviance(y, p, power=2.5))
add("tweedie_deviance_p3_0", "continuous", lambda y, p: skm.mean_tweedie_deviance(y, p, power=3.0))
add("mean_absolute_deviation", "continuous", lambda y, p: float(np.mean(np.abs(y - np.mean(y)))))
add(
    "median_absolute_deviation",
    "continuous",
    lambda y, p: float(np.median(np.abs(y - np.median(y)))),
)
add("residual_sum_of_squares", "continuous", lambda y, p: float(np.sum((p - y) ** 2)))
add("total_sum_of_squares", "continuous", lambda y, p: float(np.sum((y - np.mean(y)) ** 2)))
add("wape", "continuous", lambda y, p: float(np.sum(np.abs(y - p)) / np.sum(np.abs(y))))
add("smape", "continuous", lambda y, p: float(np.mean(2 * np.abs(y - p) / (np.abs(y) + np.abs(p)))))
add("mspe", "continuous", lambda y, p: float(np.mean(((p - y) / y) ** 2)))
add("rmspe", "continuous", lambda y, p: float(np.sqrt(np.mean(((p - y) / y) ** 2))))
add("mean_relative_error", "continuous", lambda y, p: float(np.mean((p - y) / y)))
add("median_relative_error", "continuous", lambda y, p: float(np.median((p - y) / y)))
add(
    "mean_absolute_log_error",
    "continuous",
    lambda y, p: float(np.mean(np.abs(np.log(p) - np.log(y)))),
)
add(
    "mae_over_range", "continuous", lambda y, p: float(np.mean(np.abs(p - y)) / (y.max() - y.min()))
)
add(
    "normalized_rmse_std",
    "continuous",
    lambda y, p: float(np.sqrt(np.mean((p - y) ** 2)) / np.std(y, ddof=0)),
)
add(
    "normalized_mae_mean",
    "continuous",
    lambda y, p: float(np.mean(np.abs(p - y)) / np.mean(np.abs(y))),
)
add(
    "coefficient_of_variation_rmse",
    "continuous",
    lambda y, p: float(np.sqrt(np.mean((p - y) ** 2)) / np.mean(y)),
)
add(
    "mean_squared_error_relative_to_variance",
    "continuous",
    lambda y, p: float(np.mean((p - y) ** 2) / np.var(y, ddof=0)),
)
add(
    "relative_absolute_error",
    "continuous",
    lambda y, p: float(np.sum(np.abs(p - y)) / np.sum(np.abs(y - np.mean(y)))),
)
add(
    "relative_squared_error",
    "continuous",
    lambda y, p: float(np.sum((p - y) ** 2) / np.sum((y - np.mean(y)) ** 2)),
)
add(
    "durbin_watson",
    "continuous",
    lambda y, p: float(np.sum(np.diff(p - y) ** 2) / np.sum((p - y) ** 2)),
)
add(
    "residual_standard_error",
    "continuous",
    lambda y, p: float(np.sqrt(np.sum((p - y) ** 2) / (y.size - 2))),
)
add("r2_log", "continuous", lambda y, p: skm.r2_score(np.log1p(y), np.log1p(p)))
add("r2_sqrt", "continuous", lambda y, p: skm.r2_score(np.sqrt(y), np.sqrt(p)))
add("r2_uncentered", "continuous", lambda y, p: float(1 - np.sum((p - y) ** 2) / np.sum(y**2)))
add(
    "adjusted_r2",
    "continuous",
    lambda y, p: float(1 - (1 - skm.r2_score(y, p)) * (y.size - 1) / (y.size - 2)),
)
add("r2_ranks", "continuous", lambda y, p: float(stats.spearmanr(y, p)[0] ** 2))
add("skewness_residuals", "continuous", lambda y, p: float(stats.skew(p - y, bias=False)))
add(
    "excess_kurtosis_residuals",
    "continuous",
    lambda y, p: float(stats.kurtosis(p - y, fisher=True, bias=True)),
)
add(
    "kurtosis_residuals",
    "continuous",
    lambda y, p: float(stats.kurtosis(p - y, fisher=True, bias=False)),
)
add("huber_loss", "continuous", huber)
add("huber_loss_delta_0_25", "continuous", lambda y, p: huber(y, p, 0.25))
add("huber_loss_delta_0_5", "continuous", lambda y, p: huber(y, p, 0.5))
add("huber_loss_delta_2_0", "continuous", lambda y, p: huber(y, p, 2.0))
add("huber_loss_delta_5_0", "continuous", lambda y, p: huber(y, p, 5.0))
add("huber_loss_delta_10_0", "continuous", lambda y, p: huber(y, p, 10.0))
add(
    "epsilon_insensitive",
    "continuous",
    lambda y, p: float(np.mean(np.maximum(0.0, np.abs(y - p) - 0.1))),
)
add(
    "epsilon_insensitive_0_01",
    "continuous",
    lambda y, p: float(np.mean(np.maximum(0.0, np.abs(y - p) - 0.01))),
)
add(
    "epsilon_insensitive_0_05",
    "continuous",
    lambda y, p: float(np.mean(np.maximum(0.0, np.abs(y - p) - 0.05))),
)
add(
    "epsilon_insensitive_0_2",
    "continuous",
    lambda y, p: float(np.mean(np.maximum(0.0, np.abs(y - p) - 0.2))),
)
add(
    "epsilon_insensitive_0_5",
    "continuous",
    lambda y, p: float(np.mean(np.maximum(0.0, np.abs(y - p) - 0.5))),
)
add(
    "squared_epsilon_insensitive",
    "continuous",
    lambda y, p: float(np.mean(np.maximum(0.0, np.abs(y - p) - 0.1) ** 2)),
)
add(
    "mean_lp_loss_p1_5",
    "continuous",
    lambda y, p: float(np.mean(np.abs(y - p) ** 1.5) ** (1.0 / 1.5)),
)
add(
    "mean_lp_loss_p3_0",
    "continuous",
    lambda y, p: float(np.mean(np.abs(y - p) ** 3.0) ** (1.0 / 3.0)),
)
add(
    "mean_lp_loss_p4_0",
    "continuous",
    lambda y, p: float(np.mean(np.abs(y - p) ** 4.0) ** (1.0 / 4.0)),
)
add(
    "mean_lp_loss_p5_0",
    "continuous",
    lambda y, p: float(np.mean(np.abs(y - p) ** 5.0) ** (1.0 / 5.0)),
)
add(
    "mean_lp_loss_p6_0",
    "continuous",
    lambda y, p: float(np.mean(np.abs(y - p) ** 6.0) ** (1.0 / 6.0)),
)
add(
    "mean_lp_loss_p8_0",
    "continuous",
    lambda y, p: float(np.mean(np.abs(y - p) ** 8.0) ** (1.0 / 8.0)),
)
add(
    "pinball_loss_q0_05",
    "continuous",
    lambda y, p: float(np.mean(np.maximum(0.05 * (y - p), -0.95 * (y - p)))),
)
add(
    "pinball_loss_q0_1",
    "continuous",
    lambda y, p: float(np.mean(np.maximum(0.1 * (y - p), -0.9 * (y - p)))),
)
add(
    "pinball_loss_q0_25",
    "continuous",
    lambda y, p: float(np.mean(np.maximum(0.25 * (y - p), -0.75 * (y - p)))),
)
add(
    "pinball_loss_q0_5",
    "continuous",
    lambda y, p: float(np.mean(np.maximum(0.5 * (y - p), -0.5 * (y - p)))),
)
add(
    "pinball_loss_q0_75",
    "continuous",
    lambda y, p: float(np.mean(np.maximum(0.75 * (y - p), -0.25 * (y - p)))),
)
add(
    "pinball_loss_q0_9",
    "continuous",
    lambda y, p: float(np.mean(np.maximum(0.9 * (y - p), -0.1 * (y - p)))),
)
add(
    "pinball_loss_q0_95",
    "continuous",
    lambda y, p: float(np.mean(np.maximum(0.95 * (y - p), -0.05 * (y - p)))),
)
add("pseudo_huber_loss", "continuous", lambda y, p: float(np.mean(np.sqrt(1 + (p - y) ** 2) - 1)))
add(
    "log_cosh_loss",
    "continuous",
    lambda y, p: float(np.mean(np.log((np.exp(p - y) + np.exp(y - p)) / 2))),
)
add("fair_loss", "continuous", lambda y, p: float(np.mean(np.abs(y - p) - np.log1p(np.abs(y - p)))))
add("cauchy_loss", "continuous", lambda y, p: float(np.mean(0.5 * np.log1p((y - p) ** 2))))
add("arctan_loss", "continuous", lambda y, p: float(np.mean(np.arctan(y - p) ** 2)))
add(
    "mean_absolute_error_relative_to_mean",
    "continuous",
    lambda y, p: float(np.mean(np.abs(p - y)) / np.mean(np.abs(y))),
)
add(
    "mae_over_iqr",
    "continuous",
    lambda y, p: float(np.mean(np.abs(p - y)) / (np.percentile(y, 75) - np.percentile(y, 25))),
)
add(
    "mae_weighted_by_actual",
    "continuous",
    lambda y, p: float(np.sum(np.abs(y) * np.abs(p - y)) / np.sum(np.abs(y))),
)
add(
    "mse_weighted_by_actual",
    "continuous",
    lambda y, p: float(np.sum(np.abs(y) * (p - y) ** 2) / np.sum(np.abs(y))),
)
add(
    "mape_weighted_by_actual",
    "continuous",
    lambda y, p: float(np.sum(np.abs(y) * np.abs(p - y) / np.abs(y)) / np.sum(np.abs(y))),
)
add(
    "concordance_correlation_coefficient",
    "continuous",
    lambda y, p: float(
        2
        * np.mean((y - y.mean()) * (p - p.mean()))
        / (np.var(y) + np.var(p) + (y.mean() - p.mean()) ** 2)
    ),
)
add("mase", "continuous", lambda y, p: float(np.mean(np.abs(y - p)) / np.mean(np.abs(np.diff(y)))))
add(
    "rmsse",
    "continuous",
    lambda y, p: float(np.sqrt(np.mean((y - p) ** 2)) / np.sqrt(np.mean(np.diff(y) ** 2))),
)
add(
    "residual_autocorrelation_lag1",
    "continuous",
    lambda y, p: float(np.corrcoef((p - y)[:-1], (p - y)[1:])[0, 1]),
)
add(
    "residual_autocorrelation_lag2",
    "continuous",
    lambda y, p: float(np.corrcoef((p - y)[:-2], (p - y)[2:])[0, 1]),
)

# ------------------------------------------------------------ classification
add("accuracy", "labels", lambda y, p: skm.accuracy_score(y, p))
add("balanced_accuracy", "labels", lambda y, p: skm.balanced_accuracy_score(y, p))
add("cohens_kappa", "labels", lambda y, p: skm.cohen_kappa_score(y, p))
add("f1_macro", "labels", lambda y, p: skm.f1_score(y, p, average="macro"))
add("f1_micro", "labels", lambda y, p: skm.f1_score(y, p, average="micro"))
add("f1_weighted", "labels", lambda y, p: skm.f1_score(y, p, average="weighted"))
add("f1_score", "labels", lambda y, p: skm.f1_score(y, p))
add("precision_macro", "labels", lambda y, p: skm.precision_score(y, p, average="macro"))
add("precision_micro", "labels", lambda y, p: skm.precision_score(y, p, average="micro"))
add("precision_weighted", "labels", lambda y, p: skm.precision_score(y, p, average="weighted"))
add("precision", "labels", lambda y, p: skm.precision_score(y, p))
add("recall_macro", "labels", lambda y, p: skm.recall_score(y, p, average="macro"))
add("recall_micro", "labels", lambda y, p: skm.recall_score(y, p, average="micro"))
add("recall_weighted", "labels", lambda y, p: skm.recall_score(y, p, average="weighted"))
add("recall", "labels", lambda y, p: skm.recall_score(y, p))
add("fbeta_0_25", "labels", lambda y, p: skm.fbeta_score(y, p, beta=0.25))
add("fbeta_0_5", "labels", lambda y, p: skm.fbeta_score(y, p, beta=0.5))
add("fbeta_1_5", "labels", lambda y, p: skm.fbeta_score(y, p, beta=1.5))
add("fbeta_2", "labels", lambda y, p: skm.fbeta_score(y, p, beta=2.0))
add("fbeta_3", "labels", lambda y, p: skm.fbeta_score(y, p, beta=3.0))
add("fbeta_4", "labels", lambda y, p: skm.fbeta_score(y, p, beta=4.0))
add("fbeta_0_5_macro", "labels", lambda y, p: skm.fbeta_score(y, p, beta=0.5, average="macro"))
add("fbeta_0_5_micro", "labels", lambda y, p: skm.fbeta_score(y, p, beta=0.5, average="micro"))
add(
    "fbeta_0_5_weighted", "labels", lambda y, p: skm.fbeta_score(y, p, beta=0.5, average="weighted")
)
add("fbeta_2_0_macro", "labels", lambda y, p: skm.fbeta_score(y, p, beta=2.0, average="macro"))
add("fbeta_2_0_micro", "labels", lambda y, p: skm.fbeta_score(y, p, beta=2.0, average="micro"))
add(
    "fbeta_2_0_weighted", "labels", lambda y, p: skm.fbeta_score(y, p, beta=2.0, average="weighted")
)
add("hamming_loss", "labels", lambda y, p: skm.hamming_loss(y, p))
add("hamming_score", "labels", lambda y, p: 1 - skm.hamming_loss(y, p))
add("matthews_corrcoef", "labels", lambda y, p: skm.matthews_corrcoef(y, p))
add("jaccard_macro", "labels", lambda y, p: skm.jaccard_score(y, p, average="macro"))
add("jaccard_micro", "labels", lambda y, p: skm.jaccard_score(y, p, average="micro"))
add("jaccard_weighted", "labels", lambda y, p: skm.jaccard_score(y, p, average="weighted"))
add("zero_one_loss", "labels", lambda y, p: skm.zero_one_loss(y, p))
add("error_rate", "labels", lambda y, p: 1 - skm.accuracy_score(y, p))
add("prevalence", "labels", lambda y, p: float(np.mean(y)))
add("prediction_bias", "labels", lambda y, p: float(np.mean(p)))
add(
    "specificity",
    "labels",
    lambda y, p: float(cm_binary(y, p)[1] / (cm_binary(y, p)[1] + cm_binary(y, p)[2])),
)
add(
    "false_positive_rate",
    "labels",
    lambda y, p: float(cm_binary(y, p)[2] / (cm_binary(y, p)[2] + cm_binary(y, p)[1])),
)
add(
    "false_negative_rate",
    "labels",
    lambda y, p: float(cm_binary(y, p)[3] / (cm_binary(y, p)[3] + cm_binary(y, p)[0])),
)
add(
    "negative_predictive_value",
    "labels",
    lambda y, p: float(cm_binary(y, p)[1] / (cm_binary(y, p)[1] + cm_binary(y, p)[3])),
)
add(
    "false_discovery_rate",
    "labels",
    lambda y, p: float(cm_binary(y, p)[2] / (cm_binary(y, p)[2] + cm_binary(y, p)[0])),
)
add(
    "false_omission_rate",
    "labels",
    lambda y, p: float(cm_binary(y, p)[3] / (cm_binary(y, p)[3] + cm_binary(y, p)[1])),
)
add(
    "threat_score",
    "labels",
    lambda y, p: float(
        cm_binary(y, p)[0] / (cm_binary(y, p)[0] + cm_binary(y, p)[2] + cm_binary(y, p)[3])
    ),
)
add(
    "dice_score",
    "labels",
    lambda y, p: float(
        2 * cm_binary(y, p)[0] / (2 * cm_binary(y, p)[0] + cm_binary(y, p)[2] + cm_binary(y, p)[3])
    ),
)
add(
    "jaccard_score",
    "labels",
    lambda y, p: float(
        cm_binary(y, p)[0] / (cm_binary(y, p)[0] + cm_binary(y, p)[2] + cm_binary(y, p)[3])
    ),
)
add(
    "fowlkes_mallows_index",
    "labels",
    lambda y, p: float(
        cm_binary(y, p)[0]
        / np.sqrt(
            (cm_binary(y, p)[0] + cm_binary(y, p)[2]) * (cm_binary(y, p)[0] + cm_binary(y, p)[3])
        )
    ),
)
add(
    "youden_j",
    "labels",
    lambda y, p: float(
        cm_binary(y, p)[0] / (cm_binary(y, p)[0] + cm_binary(y, p)[3])
        + cm_binary(y, p)[1] / (cm_binary(y, p)[1] + cm_binary(y, p)[2])
        - 1
    ),
)
add(
    "informedness",
    "labels",
    lambda y, p: float(
        cm_binary(y, p)[0] / (cm_binary(y, p)[0] + cm_binary(y, p)[3])
        + cm_binary(y, p)[1] / (cm_binary(y, p)[1] + cm_binary(y, p)[2])
        - 1
    ),
)
add(
    "markedness",
    "labels",
    lambda y, p: float(
        cm_binary(y, p)[0] / (cm_binary(y, p)[0] + cm_binary(y, p)[2])
        + cm_binary(y, p)[1] / (cm_binary(y, p)[1] + cm_binary(y, p)[3])
        - 1
    ),
)
add(
    "geometric_mean_score",
    "labels",
    lambda y, p: float(
        np.sqrt(
            (cm_binary(y, p)[0] / (cm_binary(y, p)[0] + cm_binary(y, p)[3]))
            * (cm_binary(y, p)[1] / (cm_binary(y, p)[1] + cm_binary(y, p)[2]))
        )
    ),
)
add(
    "class_imbalance_ratio",
    "labels",
    lambda y, p: float(np.bincount(y).max() / np.bincount(y).min()),
)
add("balanced_error_rate", "labels", lambda y, p: 1 - skm.balanced_accuracy_score(y, p))
add(
    "positive_likelihood_ratio",
    "labels",
    lambda y, p: float(
        (cm_binary(y, p)[0] / (cm_binary(y, p)[0] + cm_binary(y, p)[3]))
        / (cm_binary(y, p)[2] / (cm_binary(y, p)[2] + cm_binary(y, p)[1]))
    ),
)
add(
    "negative_likelihood_ratio",
    "labels",
    lambda y, p: float(
        (cm_binary(y, p)[3] / (cm_binary(y, p)[3] + cm_binary(y, p)[0]))
        / (cm_binary(y, p)[1] / (cm_binary(y, p)[1] + cm_binary(y, p)[2]))
    ),
)
add(
    "diagnostic_odds_ratio",
    "labels",
    lambda y, p: float(
        cm_binary(y, p)[0] * cm_binary(y, p)[1] / (cm_binary(y, p)[2] * cm_binary(y, p)[3])
    ),
)
add(
    "f1_class_0",
    "labels",
    lambda y, p: float(
        2
        * per_class(y, p, 0)[0]
        / (2 * per_class(y, p, 0)[0] + per_class(y, p, 0)[2] + per_class(y, p, 0)[3])
    ),
)
add(
    "precision_class_0",
    "labels",
    lambda y, p: float(
        per_class(y, p, 0)[0] / (per_class(y, p, 0)[0] + per_class(y, p, 0)[2])
        if False
        else per_class(y, p, 0)[0] / (per_class(y, p, 0)[0] + per_class(y, p, 0)[2])
    ),
)
add(
    "recall_class_0",
    "labels",
    lambda y, p: float(per_class(y, p, 0)[0] / (per_class(y, p, 0)[0] + per_class(y, p, 0)[3])),
)
add(
    "specificity_class_0",
    "labels",
    lambda y, p: float(per_class(y, p, 0)[1] / (per_class(y, p, 0)[1] + per_class(y, p, 0)[2])),
)
add(
    "npv_class_0",
    "labels",
    lambda y, p: float(per_class(y, p, 0)[1] / (per_class(y, p, 0)[1] + per_class(y, p, 0)[3])),
)
add(
    "false_positive_rate_macro",
    "labels",
    lambda y, p: float(
        np.mean(
            [
                per_class(y, p, c)[2] / (per_class(y, p, c)[2] + per_class(y, p, c)[1])
                for c in np.unique(y)
            ]
        )
    ),
)
add(
    "false_negative_rate_macro",
    "labels",
    lambda y, p: float(
        np.mean(
            [
                per_class(y, p, c)[3] / (per_class(y, p, c)[3] + per_class(y, p, c)[0])
                for c in np.unique(y)
            ]
        )
    ),
)
add(
    "specificity_macro",
    "labels",
    lambda y, p: float(
        np.mean(
            [
                per_class(y, p, c)[1] / (per_class(y, p, c)[1] + per_class(y, p, c)[2])
                for c in np.unique(y)
            ]
        )
    ),
)
add(
    "npv_macro",
    "labels",
    lambda y, p: float(
        np.mean(
            [
                per_class(y, p, c)[1] / (per_class(y, p, c)[1] + per_class(y, p, c)[3])
                for c in np.unique(y)
            ]
        )
    ),
)

# multilabel
add(
    "multilabel_f1_macro",
    "multilabel",
    lambda y, p: skm.f1_score(y, p, average="macro", zero_division=0),
)
add(
    "multilabel_f1_micro",
    "multilabel",
    lambda y, p: skm.f1_score(y, p, average="micro", zero_division=0),
)
add(
    "multilabel_f1_weighted",
    "multilabel",
    lambda y, p: skm.f1_score(y, p, average="weighted", zero_division=0),
)
add(
    "multilabel_f1_samples",
    "multilabel",
    lambda y, p: skm.f1_score(y, p, average="samples", zero_division=0),
)
add(
    "multilabel_precision_macro",
    "multilabel",
    lambda y, p: skm.precision_score(y, p, average="macro", zero_division=0),
)
add(
    "multilabel_precision_micro",
    "multilabel",
    lambda y, p: skm.precision_score(y, p, average="micro", zero_division=0),
)
add(
    "multilabel_precision_samples",
    "multilabel",
    lambda y, p: skm.precision_score(y, p, average="samples", zero_division=0),
)
add(
    "multilabel_precision_weighted",
    "multilabel",
    lambda y, p: skm.precision_score(y, p, average="weighted", zero_division=0),
)
add(
    "multilabel_recall_macro",
    "multilabel",
    lambda y, p: skm.recall_score(y, p, average="macro", zero_division=0),
)
add(
    "multilabel_recall_micro",
    "multilabel",
    lambda y, p: skm.recall_score(y, p, average="micro", zero_division=0),
)
add(
    "multilabel_recall_samples",
    "multilabel",
    lambda y, p: skm.recall_score(y, p, average="samples", zero_division=0),
)
add(
    "multilabel_recall_weighted",
    "multilabel",
    lambda y, p: skm.recall_score(y, p, average="weighted", zero_division=0),
)
add("multilabel_zero_one_loss", "multilabel", lambda y, p: skm.zero_one_loss(y, p))
add("multilabel_hamming_loss", "multilabel", lambda y, p: skm.hamming_loss(y, p))
add(
    "multilabel_jaccard_micro",
    "multilabel",
    lambda y, p: skm.jaccard_score(y, p, average="micro", zero_division=0),
)
add("subset_accuracy", "multilabel", lambda y, p: float(np.all(y == p, axis=1).mean()))

# ---------------------------------------------------------------- clustering
add("silhouette_score", "features_labels", lambda X, lab: skm.silhouette_score(X, lab))
add(
    "silhouette_cosine",
    "features_labels",
    lambda X, lab: skm.silhouette_score(X, lab, metric="cosine"),
)
add(
    "silhouette_manhattan",
    "features_labels",
    lambda X, lab: skm.silhouette_score(X, lab, metric="manhattan"),
)
add(
    "silhouette_squared",
    "features_labels",
    lambda X, lab: skm.silhouette_score(X, lab, metric="sqeuclidean"),
)
add("davies_bouldin_score", "features_labels", lambda X, lab: skm.davies_bouldin_score(X, lab))
add(
    "calinski_harabasz_score", "features_labels", lambda X, lab: skm.calinski_harabasz_score(X, lab)
)
add("n_clusters", "features_labels", lambda X, lab: float(len(np.unique(lab))))
add(
    "largest_cluster_fraction",
    "features_labels",
    lambda X, lab: float(np.bincount(lab).max() / len(lab)),
)
add(
    "smallest_cluster_fraction",
    "features_labels",
    lambda X, lab: float(np.bincount(lab)[np.bincount(lab) > 0].min() / len(lab)),
)
add(
    "cluster_balance",
    "features_labels",
    lambda X, lab: float(np.bincount(lab)[np.bincount(lab) > 0].min() / np.bincount(lab).max()),
)
add("total_ss", "features_labels", lambda X, lab: float(np.sum((X - X.mean(axis=0)) ** 2)))
add(
    "within_cluster_ss",
    "features_labels",
    lambda X, lab: float(
        sum(np.sum((X[lab == c] - X[lab == c].mean(axis=0)) ** 2) for c in np.unique(lab))
    ),
)
add("cluster_size_max", "features_labels", lambda X, lab: float(np.bincount(lab).max()))
add(
    "cluster_size_min",
    "features_labels",
    lambda X, lab: float(np.bincount(lab)[np.bincount(lab) > 0].min()),
)
add("cluster_size_mean", "features_labels", lambda X, lab: float(np.bincount(lab).mean()))
add("cluster_size_median", "features_labels", lambda X, lab: float(np.median(np.bincount(lab))))
add("cluster_size_std", "features_labels", lambda X, lab: float(np.std(np.bincount(lab), ddof=1)))
add("noise_fraction", "features_labels", lambda X, lab: float(np.mean(lab == -1)))
add(
    "inertia",
    "features_labels",
    lambda X, lab: float(
        sum(np.sum((X[lab == c] - X[lab == c].mean(axis=0)) ** 2) for c in np.unique(lab))
    ),
)
add(
    "mean_radius",
    "features_labels",
    lambda X, lab: float(
        np.mean(
            [
                np.mean(np.sqrt(np.sum((X[lab == c] - X[lab == c].mean(axis=0)) ** 2, axis=1)))
                for c in np.unique(lab)
            ]
        )
    ),
)
add(
    "max_radius",
    "features_labels",
    lambda X, lab: float(
        np.max(
            [
                np.mean(np.sqrt(np.sum((X[lab == c] - X[lab == c].mean(axis=0)) ** 2, axis=1)))
                for c in np.unique(lab)
            ]
        )
    ),
)
add(
    "centroid_norm_mean",
    "features_labels",
    lambda X, lab: float(
        np.mean([np.linalg.norm(X[lab == c].mean(axis=0)) for c in np.unique(lab)])
    ),
)
add(
    "centroid_spread",
    "features_labels",
    lambda X, lab: float(
        np.mean([np.linalg.norm(X[lab == c].mean(axis=0) - X.mean(axis=0)) for c in np.unique(lab)])
    ),
)

add("adjusted_rand_index", "clusters", lambda y, p: skm.adjusted_rand_score(y, p))
add("rand_index", "clusters", lambda y, p: skm.rand_score(y, p))
add(
    "cluster_nmi_max",
    "clusters",
    lambda y, p: skm.normalized_mutual_info_score(y, p, average_method="max"),
)
add(
    "cluster_nmi_arithmetic",
    "clusters",
    lambda y, p: skm.normalized_mutual_info_score(y, p, average_method="arithmetic"),
)
add(
    "cluster_nmi_geometric",
    "clusters",
    lambda y, p: skm.normalized_mutual_info_score(y, p, average_method="geometric"),
)
add(
    "cluster_nmi_min",
    "clusters",
    lambda y, p: skm.normalized_mutual_info_score(y, p, average_method="min"),
)
add("homogeneity_score", "clusters", lambda y, p: skm.homogeneity_score(y, p))
add("completeness_score", "clusters", lambda y, p: skm.completeness_score(y, p))
add("v_measure_score", "clusters", lambda y, p: skm.v_measure_score(y, p))
add("fowlkes_mallows_score", "clusters", lambda y, p: skm.fowlkes_mallows_score(y, p))
add(
    "pair_tp",
    "clusters",
    lambda y, p: float(
        sum(1 for i in range(len(y)) for j in range(i + 1, len(y)) if y[i] == y[j] and p[i] == p[j])
    ),
)
add(
    "pair_fn",
    "clusters",
    lambda y, p: float(
        sum(1 for i in range(len(y)) for j in range(i + 1, len(y)) if y[i] == y[j] and p[i] != p[j])
    ),
)
add(
    "pair_fp",
    "clusters",
    lambda y, p: float(
        sum(1 for i in range(len(y)) for j in range(i + 1, len(y)) if y[i] != y[j] and p[i] == p[j])
    ),
)
add(
    "pair_tn",
    "clusters",
    lambda y, p: float(
        sum(1 for i in range(len(y)) for j in range(i + 1, len(y)) if y[i] != y[j] and p[i] != p[j])
    ),
)
add("cluster_entropy_true", "clusters", lambda y, p: ent(np.unique(y, return_counts=True)[1]))
add("cluster_entropy_pred", "clusters", lambda y, p: ent(np.unique(p, return_counts=True)[1]))
add(
    "cluster_vi",
    "clusters",
    lambda y, p: float(
        ent(np.unique(y, return_counts=True)[1])
        + ent(np.unique(p, return_counts=True)[1])
        - 2 * mi(y, p)
    ),
)
add("cluster_information_gain", "clusters", lambda y, p: mi(y, p))
add("cluster_mutual_information", "clusters", lambda y, p: mi(y, p))
add(
    "cluster_uncertainty_coefficient",
    "clusters",
    lambda y, p: float(mi(y, p) / ent(np.unique(y, return_counts=True)[1])),
)
add("cluster_majority_baseline", "clusters", lambda y, p: float(np.bincount(y).max() / len(y)))
add("cluster_size_entropy", "features_labels", lambda X, lab: ent(np.bincount(lab)))
add(
    "cluster_entropy_ratio",
    "features_labels",
    lambda X, lab: float(ent(np.bincount(lab)) / np.log2(len(np.unique(lab)))),
)


# ------------------------------------------------------------------- distance
def vec(name, ref):
    add(name, "vectors", ref)


vec("euclidean_distance", lambda a, b: ssd.euclidean(a, b))
vec("manhattan_distance", lambda a, b: ssd.cityblock(a, b))
vec("chebyshev_distance", lambda a, b: ssd.chebyshev(a, b))
vec("canberra_distance", lambda a, b: ssd.canberra(a, b))
vec("bray_curtis_distance", lambda a, b: ssd.braycurtis(a, b))
vec("cosine_distance", lambda a, b: ssd.cosine(a, b))
vec("correlation_distance", lambda a, b: ssd.correlation(a, b))
vec("squared_euclidean_distance", lambda a, b: ssd.sqeuclidean(a, b))
vec("minkowski_p3", lambda a, b: ssd.minkowski(a, b, 3))
vec("minkowski_p4", lambda a, b: ssd.minkowski(a, b, 4))
vec("minkowski_p5", lambda a, b: ssd.minkowski(a, b, 5))
vec("hamming_numeric_distance", lambda a, b: ssd.hamming(a, b))
vec(
    "jaccard_numeric_distance",
    lambda a, b: float(1 - np.minimum(*hist(a, b)).sum() / np.maximum(*hist(a, b)).sum()),
)
vec(
    "dice_numeric_distance",
    lambda a, b: float(
        1 - 2 * np.minimum(*hist(a, b)).sum() / (hist(a, b)[0].sum() + hist(a, b)[1].sum())
    ),
)
vec("intersection_distance", lambda a, b: float(1 - np.minimum(*hist(a, b)).sum()))
vec(
    "hellinger_distance",
    lambda a, b: float(
        np.sqrt(np.sum((np.sqrt(hist(a, b)[0]) - np.sqrt(hist(a, b)[1])) ** 2)) / np.sqrt(2)
    ),
)
vec("jensen_shannon_distance", lambda a, b: float(ssd.jensenshannon(hist(a, b)[0], hist(a, b)[1])))
vec(
    "chi_square_distance",
    lambda a, b: float(
        np.sum((hist(a, b)[0] - hist(a, b)[1]) ** 2 / (hist(a, b)[0] + hist(a, b)[1]))
    ),
)
vec("lorentzian_distance", lambda a, b: float(np.sum(np.log1p(np.abs(a - b)))))
vec("mean_absolute_difference", lambda a, b: float(np.mean(np.abs(a - b))))
vec("median_absolute_difference", lambda a, b: float(np.median(np.abs(a - b))))
vec("root_mean_squared_difference", lambda a, b: float(np.sqrt(np.mean((a - b) ** 2))))
vec(
    "total_variation_distance",
    lambda a, b: float(0.5 * np.abs(hist(a, b)[0] - hist(a, b)[1]).sum()),
)
vec(
    "wave_hedges_distance",
    lambda a, b: float(np.sum(np.abs(a - b) / np.maximum(np.abs(a), np.abs(b)))),
)
vec(
    "ruzicka_distance",
    lambda a, b: float(np.sum(np.abs(a - b)) / np.sum(np.maximum(np.abs(a), np.abs(b)))),
)
vec(
    "soergel_distance",
    lambda a, b: float(np.sum(np.abs(a - b)) / np.sum(np.maximum(np.abs(a), np.abs(b)))),
)
vec(
    "kulczynski_numeric_distance",
    lambda a, b: float(np.sum(np.abs(a - b)) / np.sum(np.minimum(np.abs(a), np.abs(b)))),
)
vec("lancaster_distance", lambda a, b: float(np.sum(np.abs(a - b) / (a + b))))
vec("penrose_distance", lambda a, b: float(np.mean(np.abs(a - b))))
vec(
    "normalized_euclidean",
    lambda a, b: float(np.sqrt(np.sum(((a - b) / np.ptp(np.concatenate([a, b]))) ** 2))),
)
vec(
    "angular_distance",
    lambda a, b: float(np.arccos(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))) / np.pi),
)
vec(
    "additive_symmetric_distance",
    lambda a, b: float(np.sum(np.abs(a - b) / (np.abs(a) + np.abs(b)))),
)
vec("gower_distance", lambda a, b: float(np.mean(np.abs(a - b) / np.ptp(np.concatenate([a, b])))))
vec(
    "standardized_mahalanobis",
    lambda a, b: float(np.sqrt(np.mean(((a - b) / (np.std(np.concatenate([a, b])) or 1.0)) ** 2))),
)
vec(
    "wasserstein_1d",
    lambda a, b: float(np.sum(np.abs(np.cumsum(hist(a, b)[0]) - np.cumsum(hist(a, b)[1])))),
)
vec(
    "wasserstein_p2",
    lambda a, b: float(np.sqrt(np.sum((np.cumsum(hist(a, b)[0]) - np.cumsum(hist(a, b)[1])) ** 2))),
)
vec(
    "kolmogorov_smirnov_distance",
    lambda a, b: float(np.max(np.abs(np.cumsum(hist(a, b)[0]) - np.cumsum(hist(a, b)[1])))),
)
vec(
    "cramer_von_mises",
    lambda a, b: float(np.mean((np.cumsum(hist(a, b)[0]) - np.cumsum(hist(a, b)[1])) ** 2)),
)
vec(
    "anderson_darling",
    lambda a, b: float(
        np.sum(
            (np.cumsum(hist(a, b)[0]) - np.cumsum(hist(a, b)[1])) ** 2
            / np.maximum(hist(a, b)[0] * (1 - hist(a, b)[0]), 1e-12)
        )
    ),
)
vec(
    "topsoe_distance",
    lambda a, b: float(
        np.sum(
            np.abs(hist(a, b)[0] - hist(a, b)[1]) * np.log1p(np.abs(hist(a, b)[0] - hist(a, b)[1]))
        )
    ),
)
vec(
    "sorensen_numeric_distance",
    lambda a, b: float(
        np.sum(np.abs(hist(a, b)[0] - hist(a, b)[1])) / np.sum(hist(a, b)[0] + hist(a, b)[1])
    ),
)
vec(
    "tanimoto_numeric_distance",
    lambda a, b: float(
        np.sum(np.abs(hist(a, b)[0] - hist(a, b)[1])) / np.sum(hist(a, b)[0] + hist(a, b)[1])
    ),
)
vec(
    "ochiai_numeric_distance",
    lambda a, b: float(
        1
        - np.sum(hist(a, b)[0] * hist(a, b)[1])
        / np.sqrt(np.sum(hist(a, b)[0] ** 2) * np.sum(hist(a, b)[1] ** 2))
    ),
)
vec("geometric_euclidean", lambda a, b: float(np.exp(np.mean(np.log(np.abs(a - b) + 1e-12)))))
add("levenshtein_distance", "strings", lambda a, b: float(lev(a, b)))
add("hamming_string_distance", "strings", lambda a, b: float(sum(x != y for x, y in zip(a, b))))

# ---------------------------------------------------------------- information
add("shannon_entropy", "discrete", lambda a, b: ent(np.unique(a, return_counts=True)[1]))
add(
    "shannon_entropy_nats",
    "discrete",
    lambda a, b: ent(np.unique(a, return_counts=True)[1], base=math.e),
)
add("joint_entropy_nats", "discrete", lambda a, b: ent(joint_counts(a, b).ravel(), base=math.e))
add("joint_entropy_bits", "discrete", lambda a, b: ent(joint_counts(a, b).ravel()))
add("mutual_information", "discrete", lambda a, b: mi(a, b))
add("mutual_information_nats", "discrete", lambda a, b: mi(a, b, base=math.e))
add("max_entropy", "discrete", lambda a, b: float(np.log2(len(np.unique(a)))))
add(
    "normalized_entropy",
    "discrete",
    lambda a, b: ent(np.unique(a, return_counts=True)[1]) / float(np.log2(len(np.unique(a)))),
)
add("perplexity", "discrete", lambda a, b: float(2 ** ent(np.unique(a, return_counts=True)[1])))
add(
    "effective_number_of_states",
    "discrete",
    lambda a, b: float(2 ** ent(np.unique(a, return_counts=True)[1])),
)
add("hartley_entropy", "discrete", lambda a, b: float(np.log2(len(np.unique(a)))))
add(
    "conditional_entropy_x_given_y",
    "discrete",
    lambda a, b: ent(np.unique(a, return_counts=True)[1]) - mi(a, b),
)
add(
    "conditional_entropy_y_given_x",
    "discrete",
    lambda a, b: ent(np.unique(b, return_counts=True)[1]) - mi(a, b),
)
add("information_gain", "discrete", lambda a, b: mi(a, b))
add(
    "variation_of_information",
    "discrete",
    lambda a, b: (
        ent(np.unique(a, return_counts=True)[1])
        + ent(np.unique(b, return_counts=True)[1])
        - 2 * mi(a, b)
    ),
)
add(
    "gini_impurity",
    "discrete",
    lambda a, b: float(1 - ((np.unique(a, return_counts=True)[1] / len(a)) ** 2).sum()),
)
add(
    "gini_simpson_index",
    "discrete",
    lambda a, b: float(((np.unique(a, return_counts=True)[1] / len(a)) ** 2).sum()),
)

# ---------------------------------------------------------------- statistics
add("mean", "vectors", lambda a, b: float(np.mean(a)))
add("median", "vectors", lambda a, b: float(np.median(a)))
add("std_sample", "vectors", lambda a, b: float(np.std(a, ddof=1)))
add("std_population", "vectors", lambda a, b: float(np.std(a, ddof=0)))
add("variance_sample", "vectors", lambda a, b: float(np.var(a, ddof=1)))
add("variance_population", "vectors", lambda a, b: float(np.var(a, ddof=0)))
add("iqr", "vectors", lambda a, b: float(np.percentile(a, 75) - np.percentile(a, 25)))
add("value_range", "vectors", lambda a, b: float(a.max() - a.min()))
add("midrange", "vectors", lambda a, b: float((a.max() + a.min()) / 2))
add("midhinge", "vectors", lambda a, b: float((np.percentile(a, 25) + np.percentile(a, 75)) / 2))
add(
    "trimean",
    "vectors",
    lambda a, b: float((np.percentile(a, 25) + 2 * np.median(a) + np.percentile(a, 75)) / 4),
)
add("percentile_10", "vectors", lambda a, b: float(np.percentile(a, 10)))
add("percentile_25", "vectors", lambda a, b: float(np.percentile(a, 25)))
add("percentile_75", "vectors", lambda a, b: float(np.percentile(a, 75)))
add("percentile_90", "vectors", lambda a, b: float(np.percentile(a, 90)))
add("percentile_95", "vectors", lambda a, b: float(np.percentile(a, 95)))
add("geometric_mean", "vectors", lambda a, b: float(stats.gmean(a)))
add("harmonic_mean", "vectors", lambda a, b: float(stats.hmean(a)))
add("coefficient_of_variation", "vectors", lambda a, b: float(np.std(a, ddof=1) / np.mean(a)))
add("relative_range", "vectors", lambda a, b: float((a.max() - a.min()) / np.mean(a)))
add(
    "quartile_coefficient_of_dispersion",
    "vectors",
    lambda a, b: float(
        (np.percentile(a, 75) - np.percentile(a, 25))
        / (np.percentile(a, 75) + np.percentile(a, 25))
    ),
)
add("skewness", "vectors", lambda a, b: float(stats.skew(a, bias=False)))
add("kurtosis", "vectors", lambda a, b: float(stats.kurtosis(a, bias=True, fisher=False)))
add("excess_kurtosis", "vectors", lambda a, b: float(stats.kurtosis(a, bias=True, fisher=True)))
add("standard_error_of_mean", "vectors", lambda a, b: float(stats.sem(a)))
add("margin_of_error_95", "vectors", lambda a, b: float(1.959963984540054 * stats.sem(a)))
add("mean_absolute_deviation_mean", "vectors", lambda a, b: float(np.mean(np.abs(a - a.mean()))))
add(
    "mean_absolute_deviation_median",
    "vectors",
    lambda a, b: float(np.mean(np.abs(a - np.median(a)))),
)
add(
    "median_absolute_deviation_median",
    "vectors",
    lambda a, b: float(np.median(np.abs(a - np.median(a)))),
)
add("pearson_correlation", "vectors", lambda a, b: float(stats.pearsonr(a, b)[0]))
add("spearman_correlation", "vectors", lambda a, b: float(stats.spearmanr(a, b)[0]))
add("kendall_tau_b", "vectors", lambda a, b: float(stats.kendalltau(a, b)[0]))
add("kendall_tau_c", "vectors", lambda a, b: float(stats.kendalltau(a, b, variant="c")[0]))
add(
    "cohens_d",
    "vectors",
    lambda a, b: float(
        (np.mean(b) - np.mean(a)) / np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    ),
)
add("glass_delta", "vectors", lambda a, b: float((np.mean(b) - np.mean(a)) / np.std(a, ddof=1)))
add(
    "cliffs_delta",
    "vectors",
    lambda a, b: float((np.sum(np.sign(b[:, None] - a[None, :])) / (a.size * b.size))),
)
add("autocorrelation_lag_1", "vectors", lambda a, b: float(np.corrcoef(a[:-1], a[1:])[0, 1]))
add("autocorrelation_lag_2", "vectors", lambda a, b: float(np.corrcoef(a[:-2], a[2:])[0, 1]))
add("autocorrelation_lag_5", "vectors", lambda a, b: float(np.corrcoef(a[:-5], a[5:])[0, 1]))
add(
    "bowley_skewness",
    "vectors",
    lambda a, b: float(
        (np.percentile(a, 75) + np.percentile(a, 25) - 2 * np.median(a))
        / (np.percentile(a, 75) - np.percentile(a, 25))
    ),
)
add(
    "spearman_footrule",
    "vectors",
    lambda a, b: float(np.abs(rank(a) - rank(b)).sum() / (len(a) ** 2 / 2)),
)
add("trimmed_mean_10", "vectors", lambda a, b: float(stats.trim_mean(a, 0.1)))
add("trimmed_mean_20", "vectors", lambda a, b: float(stats.trim_mean(a, 0.2)))

# ------------------------------------------------------------------- ranking
add("roc_auc", "scores", lambda y, s: skm.roc_auc_score(y, s))
add("average_precision", "scores", lambda y, s: skm.average_precision_score(y, s))
add("precision_at_10", "scores", lambda y, s: float(sum(y[i] for i in np.argsort(-s)[:10]) / 10))
add("recall_at_10", "scores", lambda y, s: float(sum(y[i] for i in np.argsort(-s)[:10]) / y.sum()))
add(
    "f1_at_10",
    "scores",
    lambda y, s: float(2 * sum(y[i] for i in np.argsort(-s)[:10]) / (10 + y.sum())),
)
add("hit_rate_at_10", "scores", lambda y, s: float(sum(y[i] for i in np.argsort(-s)[:10]) > 0))
add(
    "mean_reciprocal_rank",
    "scores",
    lambda y, s: float(1.0 / (np.where(np.asarray(y)[np.argsort(-s)] == 1)[0][0] + 1)),
)
add(
    "dcg_at_10",
    "scores",
    lambda y, s: float(sum(y[i] / np.log2(pos + 2) for pos, i in enumerate(np.argsort(-s)[:10]))),
)
add(
    "ndcg_at_10",
    "scores",
    lambda y, s: float(
        sum(y[i] / np.log2(pos + 2) for pos, i in enumerate(np.argsort(-s)[:10]))
        / sum(y[i] / np.log2(pos + 2) for pos, i in enumerate(np.argsort(-y)[:10]))
    ),
)
add(
    "dcg_at_5",
    "scores",
    lambda y, s: float(sum(y[i] / np.log2(pos + 2) for pos, i in enumerate(np.argsort(-s)[:5]))),
)
add("precision_at_1", "scores", lambda y, s: float(sum(y[i] for i in np.argsort(-s)[:1]) / 1))
add("recall_at_1", "scores", lambda y, s: float(sum(y[i] for i in np.argsort(-s)[:1]) / y.sum()))
add("precision_at_5", "scores", lambda y, s: float(sum(y[i] for i in np.argsort(-s)[:5]) / 5))
add("recall_at_5", "scores", lambda y, s: float(sum(y[i] for i in np.argsort(-s)[:5]) / y.sum()))
add("hit_rate_at_5", "scores", lambda y, s: float(sum(y[i] for i in np.argsort(-s)[:5]) > 0))
add(
    "r_precision",
    "scores",
    lambda y, s: float(sum(y[i] for i in np.argsort(-s)[: y.sum()]) / y.sum()),
)

# --------------------------------------------------------------- probability
add("log_loss", "proba", lambda y, p: skm.log_loss(y, p))
add(
    "brier_score",
    "proba",
    lambda y, p: float(
        np.mean(np.sum((label_binarize(y, classes=np.arange(p.shape[1])) - p) ** 2, axis=1))
    ),
)
add(
    "macro_log_loss",
    "proba",
    lambda y, p: float(
        np.mean(
            [
                -np.mean(((y == c) * np.log(p[:, c])) + ((y != c) * np.log(1 - p[:, c])))
                for c in range(p.shape[1])
            ]
        )
    ),
)
add(
    "class_wise_log_loss_0",
    "proba",
    lambda y, p: float(-np.mean(((y == 0) * np.log(p[:, 0])) + ((y != 0) * np.log(1 - p[:, 0])))),
)
add(
    "class_wise_brier_0",
    "proba",
    lambda y, p: float(np.mean(((y == 0).astype(float) - p[:, 0]) ** 2)),
)
add(
    "class_wise_brier_1",
    "proba",
    lambda y, p: float(np.mean(((y == 1).astype(float) - p[:, 1]) ** 2)),
)
add(
    "class_wise_brier_2",
    "proba",
    lambda y, p: float(np.mean(((y == 2).astype(float) - p[:, 2]) ** 2)),
)
add("mean_confidence", "proba", lambda y, p: float(np.mean(p.max(axis=1))))
add(
    "max_confidence",
    "proba",
    lambda y, p: float(np.mean(np.sort(p.max(axis=1))[-max(1, int(round(len(y) * 0.1))) :])),
)
add(
    "spherical_score",
    "proba",
    lambda y, p: float(np.mean(p[np.arange(len(y)), y] / np.linalg.norm(p, axis=1))),
)
add(
    "predictive_entropy",
    "proba",
    lambda y, p: float(np.mean(-(p * np.log(np.clip(p, 1e-15, None))).sum(axis=1))),
)
add(
    "calibration_in_the_large",
    "proba",
    lambda y, p: float(abs(np.mean(p[:, -1]) - np.mean(y == p.shape[1] - 1))),
)
add("sharpness", "proba", lambda y, p: float(np.mean(p.max(axis=1))))
add("sharpness_std", "proba", lambda y, p: float(np.std(p.max(axis=1))))
add(
    "nll_normal",
    "proba",
    lambda y, p: float(-np.mean(stats.norm.logpdf(y, loc=p[:, 0], scale=p[:, 1]))),
)
add(
    "nll_laplace",
    "proba",
    lambda y, p: float(-np.mean(stats.laplace.logpdf(y, loc=p[:, 0], scale=p[:, 1]))),
)

# ---------------------------------------------------------------- timeseries
add("ts_mae", "series", lambda y, p: float(np.mean(np.abs(y - p))))
add("ts_mse", "series", lambda y, p: float(np.mean((y - p) ** 2)))
add("ts_rmse", "series", lambda y, p: float(np.sqrt(np.mean((y - p) ** 2))))
add("ts_mape", "series", lambda y, p: float(np.mean(np.abs(y - p) / np.abs(y))))
add(
    "ts_mape_symmetric",
    "series",
    lambda y, p: float(np.mean(2 * np.abs(y - p) / (np.abs(y) + np.abs(p)))),
)
add("ts_smape", "series", lambda y, p: float(np.mean(2 * np.abs(y - p) / (np.abs(y) + np.abs(p)))))
add("ts_msle", "series", lambda y, p: float(np.mean((np.log1p(y) - np.log1p(p)) ** 2)))
add("ts_rmsle", "series", lambda y, p: float(np.sqrt(np.mean((np.log1p(y) - np.log1p(p)) ** 2))))
add("ts_max_error", "series", lambda y, p: float(np.max(np.abs(y - p))))
add("ts_mean_error", "series", lambda y, p: float(np.mean(p - y)))
add("ts_bias", "series", lambda y, p: float(np.mean(p - y)))
add("ts_wape", "series", lambda y, p: float(np.sum(np.abs(y - p)) / np.sum(np.abs(y))))
add(
    "ts_r2_forecast",
    "series",
    lambda y, p: float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)),
)
add("ts_correlation_forecast", "series", lambda y, p: float(np.corrcoef(y, p)[0, 1]))
add("ts_spearman_forecast", "series", lambda y, p: float(stats.spearmanr(y, p)[0]))
add("ts_kendall_forecast", "series", lambda y, p: float(stats.kendalltau(y, p)[0]))
add(
    "ts_durbin_watson",
    "series",
    lambda y, p: float(np.sum(np.diff(p - y) ** 2) / np.sum((p - y) ** 2)),
)
add(
    "ts_autocorrelation_lag1",
    "series",
    lambda y, p: float(np.corrcoef((p - y)[:-1], (p - y)[1:])[0, 1]),
)
add(
    "ts_autocorrelation_lag2",
    "series",
    lambda y, p: float(np.corrcoef((p - y)[:-2], (p - y)[2:])[0, 1]),
)
add("ts_naive_forecast_mae", "series", lambda y, p: float(np.mean(np.abs(y[1:] - y[:-1]))))
add("ts_naive_forecast_rmse", "series", lambda y, p: float(np.sqrt(np.mean((y[1:] - y[:-1]) ** 2))))
add("ts_mase", "series", lambda y, p: float(np.mean(np.abs(y - p)) / np.mean(np.abs(np.diff(y)))))
add(
    "ts_mase_period2",
    "series",
    lambda y, p: float(np.mean(np.abs(y - p)) / np.mean(np.abs(y[2:] - y[:-2]))),
)
add(
    "ts_rmsse",
    "series",
    lambda y, p: float(np.sqrt(np.mean((y - p) ** 2)) / np.sqrt(np.mean(np.diff(y) ** 2))),
)
add(
    "ts_skill_score_mae",
    "series",
    lambda y, p: float(1 - np.mean(np.abs(y - p)) / np.mean(np.abs(y[1:] - y[:-1]))),
)
add(
    "ts_skill_score_mse",
    "series",
    lambda y, p: float(1 - np.mean((y - p) ** 2) / np.mean((y[1:] - y[:-1]) ** 2)),
)
add("ts_cumulative_error", "series", lambda y, p: float(np.sum(p - y)))
add("ts_tracking_signal", "series", lambda y, p: float(np.sum(p - y) / np.mean(np.abs(y - p))))
add("ts_rse", "series", lambda y, p: float(np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)))
add("ts_rae", "series", lambda y, p: float(np.sum(np.abs(y - p)) / np.sum(np.abs(y - y.mean()))))
add("ts_nmae", "series", lambda y, p: float(np.mean(np.abs(y - p)) / np.mean(np.abs(y))))
add("ts_median_bias", "series", lambda y, p: float(np.median(p - y)))
add("ts_error_variance", "series", lambda y, p: float(np.var(p - y)))
add("ts_error_skewness", "series", lambda y, p: float(stats.skew(p - y)))
add(
    "ts_error_kurtosis", "series", lambda y, p: float(stats.kurtosis(p - y, fisher=True, bias=True))
)
add(
    "ts_pinball_loss_q50",
    "series",
    lambda y, p: float(np.mean(np.maximum(0.5 * (y - p), -0.5 * (y - p)))),
)


# ---------------------------------------------------------------------------
# Ranking: sort by score, then count hits in the top k
# ---------------------------------------------------------------------------
def _r_rel(y_true, y_score):
    rel = np.asarray(y_true).ravel().astype(float)
    order = np.argsort(-np.asarray(y_score, dtype=float).ravel(), kind="mergesort")
    return rel[order]


def _r_precision(rel, k):
    k = min(int(k), rel.size)
    return float(rel[:k].sum() / k) if k else 0.0


def _r_recall(rel, k):
    total = float(rel.sum())
    return float(rel[: min(int(k), rel.size)].sum() / total) if total else 0.0


def _r_f1(rel, k):
    p, q = _r_precision(rel, k), _r_recall(rel, k)
    return float(2 * p * q / (p + q)) if p + q else 0.0


def _r_hit(rel, k):
    return float(np.any(rel[: min(int(k), rel.size)] > 0))


def _r_mrr(rel, k):
    for i in range(min(int(k), rel.size)):
        if rel[i] > 0:
            return 1.0 / (i + 1)
    return 0.0


def _r_ap(rel, k):
    total = float(rel.sum())
    if not total:
        return 0.0
    hits = score = 0.0
    for i in range(min(int(k), rel.size)):
        if rel[i] > 0:
            hits += 1
            score += hits / (i + 1.0)
    return float(score / total)


def _r_dcg(rel, k, linear=False):
    n = min(int(k), rel.size)
    positions = np.arange(1, n + 1, dtype=float)
    gain = rel[:n] if linear else np.power(2.0, rel[:n]) - 1.0
    return float(np.sum(gain / np.log2(positions + 1.0)))


def _r_ndcg(rel, k, linear=False):
    ideal = np.sort(rel)[::-1]
    d = _r_dcg(ideal, k, linear)
    return float(_r_dcg(rel, k, linear) / d) if d > 0 else 0.0


def _r_lift(rel, k):
    prevalence = float(np.mean(rel))
    return float(_r_precision(rel, k) / prevalence) if prevalence else 0.0


def _r_rbp(rel, k):
    n = min(int(k), rel.size)
    return float((1.0 - 0.8) * np.sum(rel[:n] * np.power(0.8, np.arange(n))))


def _r_err(rel, k):
    n = min(int(k), rel.size)
    score = 0.0
    continuation = 1.0
    for i in range(n):
        r = min(float(rel[i]), 1.0)
        score += continuation * r / (i + 1.0)
        continuation *= 1.0 - r
    return float(score)


def _r_percent_k(rel, percent):
    return max(1, int(round(rel.size * percent / 100.0)))


def _r_at(fn, k):
    return lambda y, s: float(fn(_r_rel(y, s), k))


def _r_at_linear(fn, k):
    return lambda y, s: float(fn(_r_rel(y, s), k, True))


def _r_pct(fn, percent):
    def metric(y, s):
        rel = _r_rel(y, s)
        return float(fn(rel, _r_percent_k(rel, percent)))

    return metric


def _r_full(fn):
    return lambda y, s: float(fn(_r_rel(y, s), _r_rel(y, s).size))


def _r_pr_curve(y_true, y_score):
    rel = _r_rel(y_true, y_score)
    tp = np.cumsum(rel)
    fp = np.cumsum(1.0 - rel)
    precision = tp / (tp + fp)
    recall = tp / max(tp[-1], 1.0)
    return np.r_[1.0, precision], np.r_[0.0, recall]


def _r_precision_at_recall(y_true, y_score, target):
    precision, recall = _r_pr_curve(y_true, y_score)
    mask = recall >= target
    return float(np.max(precision[mask])) if np.any(mask) else 0.0


def _r_recall_at_precision(y_true, y_score, target):
    precision, recall = _r_pr_curve(y_true, y_score)
    mask = precision >= target
    return float(np.max(recall[mask])) if np.any(mask) else 0.0


def _r_top_k(y_true, y_score, k):
    yt = np.asarray(y_true).ravel()
    scores = np.asarray(y_score, dtype=float)
    classes = np.unique(yt)
    index = np.searchsorted(classes, yt)
    top = np.argsort(-scores, axis=1)[:, : min(k, scores.shape[1])]
    return float(np.mean(np.any(top == index[:, None], axis=1)))


for _k in (1, 3, 5, 10, 20):
    add(f"precision_at_{_k}", "scores", _r_at(_r_precision, _k))
    add(f"recall_at_{_k}", "scores", _r_at(_r_recall, _k))
    add(f"f1_at_{_k}", "scores", _r_at(_r_f1, _k))
    add(f"ndcg_at_{_k}", "scores", _r_at(_r_ndcg, _k))
    add(f"ndcg_linear_at_{_k}", "scores", _r_at_linear(_r_ndcg, _k))
    add(f"average_precision_at_{_k}", "scores", _r_at(_r_ap, _k))
    add(f"mrr_at_{_k}", "scores", _r_at(_r_mrr, _k))
    add(f"hit_rate_at_{_k}", "scores", _r_at(_r_hit, _k))
    add(f"err_at_{_k}", "scores", _r_at(_r_err, _k))
    add(f"rbp_at_{_k}", "scores", _r_at(_r_rbp, _k))
    add(f"lift_at_{_k}", "scores", _r_at(_r_lift, _k))

for _k in (5, 10, 20):
    add(f"dcg_at_{_k}", "scores", _r_at(_r_dcg, _k))

for _percent in (1, 5, 10):
    add(f"precision_at_{_percent}_percent", "scores", _r_pct(_r_precision, _percent))
    add(f"recall_at_{_percent}_percent", "scores", _r_pct(_r_recall, _percent))
# The catalogue has F1 at 5% and 10% but no 1% variant.
for _percent in (5, 10):
    add(f"f1_at_{_percent}_percent", "scores", _r_pct(_r_f1, _percent))

add("precision_at_100", "scores", _r_at(_r_precision, 100))
add("recall_at_100", "scores", _r_at(_r_recall, 100))
add("average_precision_at_100", "scores", _r_at(_r_ap, 100))
add("average_precision_at_10_percent", "scores", _r_pct(_r_ap, 10))
add("mrr_at_10_percent", "scores", _r_pct(_r_mrr, 10))
add("hit_rate_at_10_percent", "scores", _r_pct(_r_hit, 10))
add("err_at_10_percent", "scores", _r_pct(_r_err, 10))
add("ndcg_at_10_percent", "scores", _r_pct(_r_ndcg, 10))
add("lift_at_10_percent", "scores", _r_pct(_r_lift, 10))
add("dcg", "scores", _r_full(_r_dcg))
add("ndcg", "scores", _r_full(_r_ndcg))
add("reciprocal_rank", "scores", _r_full(_r_mrr))
add("average_precision", "scores", _r_full(_r_ap))
add("precision_at_recall_50", "scores", lambda y, s: _r_precision_at_recall(y, s, 0.5))
add("precision_at_recall_80", "scores", lambda y, s: _r_precision_at_recall(y, s, 0.8))
add("precision_at_recall_90", "scores", lambda y, s: _r_precision_at_recall(y, s, 0.9))
add("recall_at_precision_50", "scores", lambda y, s: _r_recall_at_precision(y, s, 0.5))
add("recall_at_precision_80", "scores", lambda y, s: _r_recall_at_precision(y, s, 0.8))
add("recall_at_precision_90", "scores", lambda y, s: _r_recall_at_precision(y, s, 0.9))
for _k in (2, 3, 5, 10):
    add(f"top_{_k}_accuracy", "proba", lambda y, s, k=_k: _r_top_k(y, s, k))


# ---------------------------------------------------------------------------
# Probability: calibration, focal loss and 19 parametric likelihoods
# ---------------------------------------------------------------------------
def _p_proba(y_true, y_pred):
    yt = np.asarray(y_true).ravel()
    P = np.asarray(y_pred, dtype=float)
    if P.ndim == 1:
        P = np.column_stack([1.0 - P, P])
    classes = np.unique(yt)
    idx = np.clip(np.searchsorted(classes, yt).astype(int), 0, P.shape[1] - 1)
    return P, idx


def _p_onehot(y_true, y_pred):
    P, idx = _p_proba(y_true, y_pred)
    Y = np.zeros_like(P)
    Y[np.arange(idx.size), idx] = 1.0
    return Y, np.clip(P, 1e-12, 1.0), idx


def _p_smoothed(y_true, y_pred, smoothing):
    Y, P, _ = _p_onehot(y_true, y_pred)
    k = P.shape[1]
    target = (1.0 - smoothing) * Y + smoothing / k
    return float(-np.mean(np.sum(target * np.log(P), axis=1)))


def _p_focal(y_true, y_pred, gamma):
    P, idx = _p_proba(y_true, y_pred)
    picked = np.clip(P[np.arange(idx.size), idx], 1e-12, 1.0)
    return float(-np.mean((1.0 - picked) ** gamma * np.log(picked)))


def _p_brier_macro(y_true, y_pred):
    Y, P, _ = _p_onehot(y_true, y_pred)
    return float(np.mean(np.mean((P - Y) ** 2, axis=0)))


def _p_brier_binary(y_true, y_pred):
    P, idx = _p_proba(y_true, y_pred)
    if P.shape[1] == 2:
        pk, truth = P[:, 1], (idx == 1).astype(float)
    else:
        pk, truth = P[:, -1], (idx == P.shape[1] - 1).astype(float)
    return float(np.mean((np.clip(pk, 1e-12, 1 - 1e-12) - truth) ** 2))


def _p_bins(values, n_bins, strategy):
    if strategy == "width":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        idx = np.clip(np.digitize(values, edges[1:-1], right=False), 0, n_bins - 1)
        return [np.where(idx == b)[0] for b in range(n_bins)]
    order = np.argsort(values, kind="mergesort")
    return [chunk for chunk in np.array_split(order, n_bins) if chunk.size]


def _p_calibration(y_true, y_pred, n_bins, strategy="width", power=1.0):
    P, idx = _p_proba(y_true, y_pred)
    conf = np.clip(np.max(P, axis=1), 1e-12, 1.0 - 1e-12)
    correct = (np.argmax(P, axis=1) == idx).astype(float)
    gaps, weights = [], []
    for group in _p_bins(conf, n_bins, strategy):
        if not group.size:
            continue
        gaps.append(abs(float(np.mean(conf[group]) - np.mean(correct[group]))))
        weights.append(group.size / conf.size)
    if not gaps:
        return 0.0
    gap = np.asarray(gaps)
    weight = np.asarray(weights)
    if power == 1.0:
        return float(np.sum(weight * gap))
    if power == "max":
        return float(np.max(gap))
    return float(np.sqrt(np.sum(weight * gap**2)))


def _p_nll(y_true, y_pred, logpdf):
    y = np.asarray(y_true, dtype=float).ravel()
    P = np.asarray(y_pred, dtype=float)
    if P.ndim == 1:
        P = P[:, None]
    return float(-np.mean(logpdf(y, P)))


for _smoothing in (0.01, 0.05, 0.1, 0.2):
    add(
        f"log_loss_smoothed_{str(_smoothing).replace('.', '_')}",
        "proba",
        lambda y, p, s=_smoothing: _p_smoothed(y, p, s),
    )
for _gamma in (0.5, 1.0, 2.0, 3.0, 5.0):
    add(
        f"focal_loss_gamma_{str(_gamma).replace('.', '_')}",
        "proba",
        lambda y, p, g=_gamma: _p_focal(y, p, g),
    )
add("brier_macro", "proba", _p_brier_macro)
add("brier_binary", "proba", _p_brier_binary)
for _bins in (5, 10, 15, 20, 25):
    add(f"ece_{_bins}", "proba", lambda y, p, n=_bins: _p_calibration(y, p, n))
    add(f"mce_{_bins}", "proba", lambda y, p, n=_bins: _p_calibration(y, p, n, power="max"))
    add(
        f"rms_calibration_error_{_bins}",
        "proba",
        lambda y, p, n=_bins: _p_calibration(y, p, n, power=2),
    )
    add(
        f"ace_{_bins}",
        "proba",
        lambda y, p, n=_bins: _p_calibration(y, p, n, strategy="frequency"),
    )
for _bins in (10, 15, 20):
    add(
        f"adaptive_ece_{_bins}",
        "proba",
        lambda y, p, n=_bins: _p_calibration(y, p, n, strategy="frequency"),
    )

add(
    "nll_normal",
    "distribution_real",
    lambda y, p: _p_nll(y, p, lambda yy, P: stats.norm.logpdf(yy, P[:, 0], np.abs(P[:, 1]))),
)
add(
    "nll_laplace",
    "distribution_real",
    lambda y, p: _p_nll(y, p, lambda yy, P: stats.laplace.logpdf(yy, P[:, 0], np.abs(P[:, 1]))),
)
add(
    "nll_cauchy",
    "distribution_real",
    lambda y, p: _p_nll(y, p, lambda yy, P: stats.cauchy.logpdf(yy, P[:, 0], np.abs(P[:, 1]))),
)
add(
    "nll_logistic",
    "distribution_real",
    lambda y, p: _p_nll(y, p, lambda yy, P: stats.logistic.logpdf(yy, P[:, 0], np.abs(P[:, 1]))),
)
add(
    "nll_gumbel",
    "distribution_real",
    lambda y, p: _p_nll(y, p, lambda yy, P: stats.gumbel_r.logpdf(yy, P[:, 0], np.abs(P[:, 1]))),
)
for _df in (3, 5, 10):
    add(
        f"nll_student_t_{_df}",
        "distribution_real",
        lambda y, p, df=_df: _p_nll(
            y, p, lambda yy, P, df=df: stats.t.logpdf(yy, df, P[:, 0], np.abs(P[:, 1]))
        ),
    )
add(
    "nll_exponential",
    "distribution_positive",
    lambda y, p: _p_nll(y, p, lambda yy, P: stats.expon.logpdf(yy, scale=np.abs(P[:, 1]))),
)
for _shape in (1, 2, 5):
    add(
        f"nll_gamma_{_shape}",
        "distribution_positive",
        lambda y, p, shape=_shape: _p_nll(
            y, p, lambda yy, P, shape=shape: stats.gamma.logpdf(yy, shape, scale=np.abs(P[:, 1]))
        ),
    )
add(
    "nll_weibull",
    "distribution_positive",
    lambda y, p: _p_nll(
        y, p, lambda yy, P: stats.weibull_min.logpdf(yy, np.abs(P[:, 0]), scale=np.abs(P[:, 1]))
    ),
)
add(
    "nll_lognormal",
    "distribution_positive",
    lambda y, p: _p_nll(
        y, p, lambda yy, P: stats.lognorm.logpdf(yy, np.abs(P[:, 1]), scale=np.exp(P[:, 0]))
    ),
)
add(
    "nll_poisson",
    "distribution_count",
    lambda y, p: _p_nll(
        y, p, lambda yy, P: stats.poisson.logpmf(yy, np.clip(np.abs(P[:, 0]), 1e-9, None))
    ),
)
add(
    "nll_negative_binomial",
    "distribution_count",
    lambda y, p: _p_nll(
        y,
        p,
        lambda yy, P: stats.nbinom.logpmf(
            yy,
            1.0 / np.abs(P[:, 1]),
            1.0 - (1.0 / np.abs(P[:, 1])) / (1.0 / np.abs(P[:, 1]) + np.abs(P[:, 0])),
        ),
    ),
)
add(
    "nll_beta",
    "distribution_unit",
    lambda y, p: _p_nll(
        y,
        p,
        lambda yy, P: stats.beta.logpdf(
            np.clip(yy, 1e-9, 1 - 1e-9), np.abs(P[:, 0]), np.abs(P[:, 1])
        ),
    ),
)


def _p_crps_normal(y_true, y_pred):
    y = np.asarray(y_true, dtype=float).ravel()
    P = np.asarray(y_pred, dtype=float)
    mu, sigma = P[:, 0], np.abs(P[:, 1])
    z = (y - mu) / sigma
    phi = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return float(np.mean(sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * phi - 1 / np.sqrt(np.pi))))


def _p_crps_laplace(y_true, y_pred):
    y = np.asarray(y_true, dtype=float).ravel()
    P = np.asarray(y_pred, dtype=float)
    mu, b = P[:, 0], np.abs(P[:, 1])
    error = np.abs(y - mu)
    return float(np.mean(error + b * np.exp(-error / b) - 0.75 * b))


def _p_crps_empirical(y_true, y_pred):
    y = np.asarray(y_true, dtype=float).ravel()
    samples = np.asarray(y_pred, dtype=float)
    first = np.mean(np.abs(samples - y[:, None]), axis=1)
    m = samples.shape[1]
    if m < 2:
        return float(np.mean(first))
    ordered = np.sort(samples, axis=1)
    weights = 2 * np.arange(1, m + 1) - m - 1
    second = 2.0 * np.sum(ordered * weights[None, :], axis=1) / (m * m)
    return float(np.mean(first - 0.5 * second))


add("crps_normal", "distribution_real", _p_crps_normal)
add("crps_laplace", "distribution_real", _p_crps_laplace)
add("crps_empirical", "samples", _p_crps_empirical)


# ---------------------------------------------------------------------------
# Agreement: kappa, ICC, reliability and the split-half family
# ---------------------------------------------------------------------------
def _ag(y_true, y_pred):
    a = np.asarray(y_true)
    b = np.asarray(y_pred)
    if a.ndim == 2:
        return a.astype(float)
    if b.ndim == 2:
        return b.astype(float)
    return np.column_stack([a, b]).astype(float)


def _ag_po(mat):
    """Average exact agreement over every pair of raters."""
    m = mat.shape[1]
    if m < 2:
        return 0.0
    pairs = m * (m - 1) / 2.0
    row = []
    for values in mat:
        _, counts = np.unique(values, return_counts=True)
        row.append(float(np.sum(counts * (counts - 1) / 2.0)) / pairs)
    return float(np.mean(row))


def _ag_pi(mat):
    _, counts = np.unique(mat, return_counts=True)
    return counts / float(mat.size)


def _ag_crosstab(a, b):
    labels = np.union1d(np.unique(a), np.unique(b))
    index = {value: i for i, value in enumerate(labels)}
    table = np.zeros((labels.size, labels.size))
    np.add.at(table, ([index[x] for x in a.ravel()], [index[y] for y in b.ravel()]), 1.0)
    return table


def _ag_weights(k, kind, power=2.0):
    if kind == "nominal":
        return 1.0 - np.eye(k)
    ranks = np.arange(k, dtype=float)
    diff = np.abs(ranks[:, None] - ranks[None, :])
    if kind == "linear":
        return diff / max(k - 1, 1)
    if kind == "power":
        return (diff / max(k - 1, 1)) ** power
    rank = ranks + 1.0
    return ((rank[:, None] - rank[None, :]) / (rank[:, None] + rank[None, :])) ** 2


def _ag_kappa(mat, kind="nominal", power=2.0):
    a, b = mat[:, 0], mat[:, 1]
    table = _ag_crosstab(a, b)
    k = table.shape[0]
    if k <= 1:
        return 1.0
    n = table.sum()
    observed = table / n
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    weights = _ag_weights(k, kind, power)
    denominator = float(np.sum(weights * expected))
    if denominator <= 0:
        return 1.0 if np.allclose(observed, expected) else 0.0
    return float(1.0 - np.sum(weights * observed) / denominator)


def _ag_paired(fn):
    def metric(y_true, y_pred):
        mat = _ag(y_true, y_pred)
        pairs = list(combinations(range(mat.shape[1]), 2))
        if not pairs:
            return 0.0
        return float(np.mean([fn(mat[:, [i, j]]) for i, j in pairs]))

    return metric


def _ag_icc(mat, model="2", unit="single"):
    n, k = mat.shape
    grand = float(mat.mean())
    row = mat.mean(axis=1)
    col = mat.mean(axis=0)
    ss_rows = k * float(np.sum((row - grand) ** 2))
    ss_cols = n * float(np.sum((col - grand) ** 2))
    ss_total = float(np.sum((mat - grand) ** 2))
    ss_error = max(ss_total - ss_rows - ss_cols, 0.0)
    ms_rows = ss_rows / (n - 1) if n > 1 else 0.0
    ms_cols = ss_cols / (k - 1) if k > 1 else 0.0
    ms_error = ss_error / ((n - 1) * (k - 1)) if n > 1 and k > 1 else 0.0
    if k < 2:
        return 0.0
    if model == "1":
        if unit == "average":
            return (ms_rows - ms_error) / ms_rows if ms_rows > 0 else 0.0
        denom = ms_rows + (k - 1) * ms_error
        return (ms_rows - ms_error) / denom if denom > 0 else 0.0
    if model == "3":
        denom = ms_rows + (k - 1) * ms_error
        if unit == "average":
            return (ms_rows - ms_error) / ms_rows if ms_rows > 0 else 0.0
        return (ms_rows - ms_error) / denom if denom > 0 else 0.0
    if unit == "single":
        denom = ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n
    else:
        denom = ms_rows + (ms_cols - ms_error) / n
    return (ms_rows - ms_error) / denom if denom > 0 else 0.0


def _ag_alpha(mat, standardized=False):
    n, k = mat.shape
    if k < 2:
        return 0.0
    item = np.var(mat, axis=0, ddof=1)
    total = np.var(mat.sum(axis=1), ddof=1)
    if standardized:
        r = [np.corrcoef(mat[:, i], mat[:, j])[0, 1] for i, j in combinations(range(k), 2)]
        mean_r = float(np.mean(r)) if r else 0.0
        return k * mean_r / (1.0 + (k - 1) * mean_r) if 1 + (k - 1) * mean_r else 0.0
    return k / (k - 1) * (1.0 - float(np.sum(item)) / total) if total else 0.0


def _ag_split(mat, kind):
    k = mat.shape[1]
    if kind == "odd_even":
        return mat[:, 0::2].sum(axis=1), mat[:, 1::2].sum(axis=1)
    half = max(k // 2, 1)
    return mat[:, :half].sum(axis=1), mat[:, half:].sum(axis=1)


def _ag_split_r(mat, kind):
    first, second = _ag_split(mat, kind)
    return float(np.corrcoef(first, second)[0, 1])


def _ag_sb(mat, kind="halves"):
    r = _ag_split_r(mat, kind)
    return 2.0 * r / (1.0 + r) if 1.0 + r else 0.0


def _ag_krippendorff(mat, distance="nominal"):
    values = np.asarray(mat, dtype=float)
    labels = np.unique(values)
    k = labels.size
    if k <= 1:
        return 1.0
    index = {value: i for i, value in enumerate(labels)}
    coincidence = np.zeros((k, k))
    for row in values:
        counts = np.zeros(k)
        for value in row:
            counts[index[value]] += 1.0
        m = counts.sum()
        if m < 2:
            continue
        coincidence += (np.outer(counts, counts) - np.diag(counts)) / (m - 1.0)
    total = coincidence.sum()
    if total <= 0:
        return 0.0
    ranks = np.arange(k, dtype=float)
    if distance in ("nominal", "nominal_binary"):
        delta = 1.0 - np.eye(k)
    elif distance == "ordinal":
        delta = np.abs(ranks[:, None] - ranks[None, :]) ** 2
    elif distance == "ordinal_absolute":
        delta = np.abs(ranks[:, None] - ranks[None, :])
    elif distance == "interval":
        delta = (labels[:, None] - labels[None, :]) ** 2
    elif distance == "interval_absolute":
        delta = np.abs(labels[:, None] - labels[None, :])
    elif distance == "ratio":
        denom = labels[:, None] + labels[None, :]
        delta = ((labels[:, None] - labels[None, :]) / np.where(denom == 0, 1, denom)) ** 2
    else:
        denom = labels[:, None] + labels[None, :]
        delta = np.abs((labels[:, None] - labels[None, :]) / np.where(denom == 0, 1, denom))
    observed = float(np.sum(coincidence * delta) / total)
    marginals = coincidence.sum(axis=1)
    expected = float(np.sum(np.outer(marginals, marginals) * delta) / (total * (total - 1.0)))
    return 1.0 - observed / expected if expected else 1.0


def _ag_sem(mat):
    total = float(np.std(mat.sum(axis=1), ddof=1))
    return total * np.sqrt(max(1.0 - _ag_alpha(mat), 0.0))


def _ag_var_total(mat):
    return float(np.var(mat.sum(axis=1), ddof=1))


def _ag_var_error(mat):
    return _ag_var_total(mat) * max(1.0 - _ag_alpha(mat), 0.0)


def _ag_separation(mat, persons=True):
    error = np.sqrt(max(_ag_var_error(mat), 0.0))
    if persons:
        true = np.sqrt(max(_ag_var_total(mat) - _ag_var_error(mat), 0.0))
    else:
        true = np.sqrt(max(float(np.var(mat.mean(axis=0), ddof=1)) * mat.shape[0], 0.0))
    return true / error if error else 0.0


def _ag_bland(mat):
    diff = mat[:, 0] - mat[:, 1]
    z = 1.959963984540054
    avg = (mat[:, 0] + mat[:, 1]) / 2.0
    return diff, z * float(np.std(diff, ddof=1)), avg


for _kind, _power in (("linear", 2.0), ("power", 2.0), ("ratio", 2.0)):
    _name = {
        "linear": "weighted_kappa_linear",
        "ratio": "weighted_kappa_ratio",
    }.get(_kind, "weighted_kappa_quadratic")
    add(_name, "ratings", lambda y, p, k=_kind: _ag_kappa(_ag(y, p), k))
for _power in (3.0, 4.0, 5.0, 6.0):
    add(
        f"kappa_weight_p{int(_power)}",
        "ratings",
        lambda y, p, w=_power: _ag_kappa(_ag(y, p), "power", w),
    )

add("cohen_kappa_raters", "ratings", lambda y, p: _ag_kappa(_ag(y, p)))
add("pabak", "ratings", lambda y, p: 2.0 * _ag_po(_ag(y, p)) - 1.0)
add("observed_agreement", "ratings", lambda y, p: _ag_po(_ag(y, p)))
add("percent_agreement", "ratings", lambda y, p: _ag_po(_ag(y, p)))


def _ag_conger(y_true, y_pred):
    mat = _ag(y_true, y_pred)
    p = _ag_pi(mat)
    po = _ag_po(mat)
    pe = float(np.sum(p**2))
    return (po - pe) / (1.0 - pe) if 1.0 - pe else 1.0


add("conger_kappa", "ratings", _ag_conger)
add("scotts_pi", "ratings", _ag_conger)


def _ag_fleiss(y_true, y_pred):
    mat = _ag(y_true, y_pred)
    n, m = mat.shape
    labels = np.unique(mat)
    counts = np.zeros((n, labels.size))
    for column, value in enumerate(labels):
        counts[:, column] = np.sum(mat == value, axis=1)
    per_row = (np.sum(counts**2, axis=1) - m) / (m * (m - 1.0))
    po = float(np.mean(per_row))
    p = counts.sum(axis=0) / (n * m)
    pe = float(np.sum(p**2))
    return (po - pe) / (1.0 - pe) if 1.0 - pe else 1.0


add("fleiss_kappa", "ratings", _ag_fleiss)


def _ag_free_marginal(y_true, y_pred):
    mat = _ag(y_true, y_pred)
    k = max(np.unique(mat).size, 2)
    po = _ag_po(mat)
    return (po - 1.0 / k) / (1.0 - 1.0 / k)


add("randolph_kappa", "ratings", _ag_free_marginal)
add("brennan_prediger", "ratings", _ag_free_marginal)


def _ag_ac1(y_true, y_pred):
    mat = _ag(y_true, y_pred)
    labels = np.unique(mat)
    q = max(labels.size, 2)
    p = _ag_pi(mat)
    po = _ag_po(mat)
    pe = float(np.sum(p * (1.0 - p)) / (q - 1))
    return (po - pe) / (1.0 - pe) if 1.0 - pe else 1.0


def _ag_ac2(y_true, y_pred):
    mat = _ag(y_true, y_pred)
    labels = np.unique(mat)
    weights = _ag_weights(labels.size, "linear")
    pairs = list(combinations(range(mat.shape[1]), 2))
    observed = []
    for i, j in pairs:
        rows = [
            weights[
                int(np.searchsorted(labels, mat[row, i])), int(np.searchsorted(labels, mat[row, j]))
            ]
            for row in range(mat.shape[0])
        ]
        observed.append(1.0 - float(np.mean(rows)))
    po = float(np.mean(observed))
    p = _ag_pi(mat)
    pe = float(np.sum((1.0 - weights) * np.outer(p, p)))
    return (po - pe) / (1.0 - pe) if 1.0 - pe else 1.0


add("gwet_ac1", "ratings", _ag_ac1)
add("gwet_ac2", "ratings", _ag_ac2)
add("expected_agreement", "ratings", lambda y, p: float(np.sum(_ag_pi(_ag(y, p)) ** 2)))


def _ag_set_mat(kind, mat):
    a, b = mat[:, 0], mat[:, 1]
    threshold = np.median(np.concatenate([a, b]))
    x, y = a > threshold, b > threshold
    inter = float(np.sum(x & y))
    if kind == "jaccard":
        union = float(np.sum(x | y))
        return inter / union if union else 0.0
    total = float(np.sum(x) + np.sum(y))
    return 2.0 * inter / total if total else 0.0


def _ag_set(kind):
    return lambda y, p: _ag_set_mat(kind, _ag(y, p))


add("jaccard_agreement", "ratings", _ag_set("jaccard"))
add("dice_agreement", "ratings", _ag_set("dice"))
add("mean_pairwise_jaccard", "ratings", _ag_paired(lambda m: _ag_set_mat("jaccard", m)))
add("mean_pairwise_dice", "ratings", _ag_paired(lambda m: _ag_set_mat("dice", m)))
add("mean_pairwise_percent_agreement", "ratings", _ag_paired(lambda m: _ag_po(m)))
add("mean_pairwise_kappa", "ratings", _ag_paired(lambda m: _ag_kappa(m)))


def _ag_extreme_kappa(fn):
    def metric(y_true, y_pred):
        mat = _ag(y_true, y_pred)
        values = [_ag_kappa(mat[:, [i, j]]) for i, j in combinations(range(mat.shape[1]), 2)]
        return float(fn(values)) if values else 0.0

    return metric


add("max_pairwise_kappa", "ratings", _ag_extreme_kappa(max))
add("min_pairwise_kappa", "ratings", _ag_extreme_kappa(min))
add("mean_pairwise_icc", "ratings", _ag_paired(lambda m: _ag_icc(m, "2", "single")))

for _distance in (
    "nominal",
    "ordinal",
    "interval",
    "ratio",
    "ordinal_absolute",
    "interval_absolute",
    "ratio_absolute",
    "nominal_binary",
):
    _suffix = "binary" if _distance == "nominal_binary" else _distance
    add(
        f"krippendorff_alpha_{_suffix}",
        "ratings",
        lambda y, p, d=_distance: _ag_krippendorff(_ag(y, p), d),
    )

add("icc_1_1", "ratings", lambda y, p: _ag_icc(_ag(y, p), "1", "single"))
add("icc_1_k", "ratings", lambda y, p: _ag_icc(_ag(y, p), "1", "average"))
add("icc_2_1", "ratings", lambda y, p: _ag_icc(_ag(y, p), "2", "single"))
add("icc_2_k", "ratings", lambda y, p: _ag_icc(_ag(y, p), "2", "average"))
add("icc_3_1", "ratings", lambda y, p: _ag_icc(_ag(y, p), "3", "single"))
add("icc_3_k", "ratings", lambda y, p: _ag_icc(_ag(y, p), "3", "average"))
add("icc_absolute_agreement", "ratings", lambda y, p: _ag_icc(_ag(y, p), "2", "single"))
add("icc_consistency", "ratings", lambda y, p: _ag_icc(_ag(y, p), "3", "single"))
add("icc_2_k_absolute", "ratings", lambda y, p: _ag_icc(_ag(y, p), "2", "average"))
add("icc_3_k_consistency", "ratings", lambda y, p: _ag_icc(_ag(y, p), "3", "average"))
add(
    "rho_agreement",
    "ratings",
    lambda y, p: float(
        np.corrcoef(stats.rankdata(_ag(y, p)[:, 0]), stats.rankdata(_ag(y, p)[:, 1]))[0, 1]
    ),
)

add("bland_altman_bias", "ratings", lambda y, p: float(np.mean(_ag_bland(_ag(y, p))[0])))
add("bland_altman_sd", "ratings", lambda y, p: float(np.std(_ag_bland(_ag(y, p))[0], ddof=1)))
add(
    "bland_altman_lower_loa",
    "ratings",
    lambda y, p: float(np.mean(_ag_bland(_ag(y, p))[0]) - _ag_bland(_ag(y, p))[1]),
)
add(
    "bland_altman_upper_loa",
    "ratings",
    lambda y, p: float(np.mean(_ag_bland(_ag(y, p))[0]) + _ag_bland(_ag(y, p))[1]),
)
add(
    "bland_altman_within_loa",
    "ratings",
    lambda y, p: float(
        np.mean(
            np.abs(_ag_bland(_ag(y, p))[0] - np.mean(_ag_bland(_ag(y, p))[0]))
            <= _ag_bland(_ag(y, p))[1]
        )
    ),
)


def _ag_proportional_bias(y_true, y_pred):
    diff, _, avg = _ag_bland(_ag(y_true, y_pred))
    return float(np.polyfit(avg, diff, 1)[0])


add("bland_altman_proportional_bias", "ratings", _ag_proportional_bias)


def _ag_specific(value):
    def metric(y_true, y_pred):
        mat = _ag(y_true, y_pred)
        a, b = mat[:, 0], mat[:, 1]
        both = float(np.mean((a == value) & (b == value)))
        either = float(np.mean(a == value) + np.mean(b == value))
        return 2.0 * both / either if either else 0.0

    return metric


add("positive_agreement", "ratings", _ag_specific(1))
add("negative_agreement", "ratings", _ag_specific(0))
add(
    "balanced_agreement",
    "ratings",
    lambda y, p: (_ag_specific(1)(y, p) + _ag_specific(0)(y, p)) / 2.0,
)
add(
    "prevalence_index",
    "ratings",
    lambda y, p: float(
        abs(
            np.mean(_ag(y, p)[:, 0] > np.median(_ag(y, p).ravel()))
            - np.mean(_ag(y, p)[:, 1] > np.median(_ag(y, p).ravel()))
        )
    ),
)
add(
    "bias_index",
    "ratings",
    lambda y, p: float(abs(np.mean(_ag(y, p)[:, 0]) - np.mean(_ag(y, p)[:, 1]))),
)

add("cronbach_alpha", "ratings", lambda y, p: _ag_alpha(_ag(y, p)))
add("cronbach_alpha_standardized", "ratings", lambda y, p: _ag_alpha(_ag(y, p), True))
add("coefficient_of_internal_consistency", "ratings", lambda y, p: _ag_alpha(_ag(y, p)))


def _ag_drop(fn):
    def metric(y_true, y_pred):
        mat = _ag(y_true, y_pred)
        k = mat.shape[1]
        if k < 3:
            return _ag_alpha(mat)
        return float(fn([_ag_alpha(np.delete(mat, i, axis=1)) for i in range(k)]))

    return metric


add("cronbach_alpha_drop_item_min", "ratings", _ag_drop(min))
add("cronbach_alpha_drop_item_max", "ratings", _ag_drop(max))
add("cronbach_alpha_drop_item_mean", "ratings", _ag_drop(np.mean))

add("spearman_brown", "ratings", lambda y, p: _ag_sb(_ag(y, p), "halves"))
add(
    "guttman_split_half",
    "ratings",
    lambda y, p: (
        lambda m: (
            2.0
            * (
                1.0
                - (
                    float(np.var(_ag_split(m, "odd_even")[0], ddof=1))
                    + float(np.var(_ag_split(m, "odd_even")[1], ddof=1))
                )
                / float(np.var(m.sum(axis=1), ddof=1))
            )
        )
    )(_ag(y, p)),
)


def _ag_kr20(y_true, y_pred):
    mat = _ag(y_true, y_pred)
    k = mat.shape[1]
    p = mat.mean(axis=0)
    # KR-20 mixes a population item variance p(1 - p) with the total score
    # variance, so the total uses ddof=0 as well.
    total = float(np.var(mat.sum(axis=1)))
    return k / (k - 1) * (1.0 - float(np.sum(p * (1.0 - p))) / total) if k > 1 and total else 0.0


def _ag_kr21(y_true, y_pred):
    mat = _ag(y_true, y_pred)
    k = mat.shape[1]
    total = float(np.var(mat.sum(axis=1)))
    mean = float(mat.sum(axis=1).mean())
    if k < 2 or not total:
        return 0.0
    return k / (k - 1) * (1.0 - mean * (k - mean) / (k * total))


add("kr20", "binary_ratings", _ag_kr20)
add("kr21", "binary_ratings", _ag_kr21)


def _ag_omega(y_true, y_pred):
    mat = _ag(y_true, y_pred)
    centered = mat - mat.mean(axis=0)
    std = centered.std(axis=0, ddof=1)
    std[std == 0] = 1.0
    correlation = np.corrcoef(centered / std, rowvar=False)
    correlation = np.nan_to_num(correlation)
    values, vectors = np.linalg.eigh(correlation)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    loadings = np.sqrt(np.clip(values[0], 0, None)) * vectors[:, 0]
    common = float(np.sum(loadings) ** 2)
    unique = float(np.sum(1.0 - loadings**2))
    return common / (common + unique) if common + unique else 0.0


add("mcdonald_omega", "ratings", _ag_omega)


def _ag_mean_r(mat):
    k = mat.shape[1]
    return float(
        np.mean([np.corrcoef(mat[:, i], mat[:, j])[0, 1] for i, j in combinations(range(k), 2)])
    )


add("average_inter_item_correlation", "ratings", lambda y, p: _ag_mean_r(_ag(y, p)))


def _ag_item_total(rest):
    def metric(y_true, y_pred):
        mat = _ag(y_true, y_pred)
        total = mat.sum(axis=1)
        return float(
            np.mean(
                [
                    np.corrcoef(mat[:, i], total - mat[:, i] if rest else total)[0, 1]
                    for i in range(mat.shape[1])
                ]
            )
        )

    return metric


add("mean_item_total_correlation", "ratings", _ag_item_total(False))
add("mean_item_rest_correlation", "ratings", _ag_item_total(True))
add("standard_error_of_measurement", "ratings", lambda y, p: _ag_sem(_ag(y, p)))
add(
    "relative_standard_error_of_measurement",
    "ratings",
    lambda y, p: float(np.sqrt(max(1.0 - _ag_alpha(_ag(y, p)), 0.0))),
)
add(
    "minimal_detectable_change_95",
    "ratings",
    lambda y, p: 1.959963984540054 * np.sqrt(2.0) * _ag_sem(_ag(y, p)),
)
add("test_retest_correlation", "ratings", lambda y, p: _ag_split_r(_ag(y, p), "halves"))
add("parallel_forms_correlation", "ratings", lambda y, p: _ag_split_r(_ag(y, p), "odd_even"))
add("coefficient_of_stability", "ratings", lambda y, p: _ag_split_r(_ag(y, p), "halves"))
add("coefficient_of_equivalence", "ratings", lambda y, p: _ag_split_r(_ag(y, p), "odd_even"))
add("split_half_odd_even", "ratings", lambda y, p: _ag_sb(_ag(y, p), "odd_even"))
add("split_half_first_last", "ratings", lambda y, p: _ag_sb(_ag(y, p), "halves"))
add("mean_item_variance", "ratings", lambda y, p: float(np.mean(np.var(_ag(y, p), axis=0, ddof=1))))
add("total_score_variance", "ratings", lambda y, p: _ag_var_total(_ag(y, p)))
add("person_variance", "ratings", lambda y, p: float(np.var(_ag(y, p).mean(axis=1), ddof=1)))
add("error_variance", "ratings", lambda y, p: _ag_var_error(_ag(y, p)))
add(
    "signal_to_noise_ratio",
    "ratings",
    lambda y, p: (lambda total, error: max(total - error, 0.0) / error if error else 0.0)(
        _ag_var_total(_ag(y, p)), _ag_var_error(_ag(y, p))
    ),
)
add("reliability_index", "ratings", lambda y, p: float(np.sqrt(max(_ag_alpha(_ag(y, p)), 0.0))))
add("person_separation_index", "ratings", lambda y, p: _ag_separation(_ag(y, p), True))
add(
    "person_separation_reliability",
    "ratings",
    lambda y, p: (lambda g: g * g / (1.0 + g * g))(_ag_separation(_ag(y, p), True)),
)
add("item_separation_index", "ratings", lambda y, p: _ag_separation(_ag(y, p), False))
add(
    "item_separation_reliability",
    "ratings",
    lambda y, p: (lambda g: g * g / (1.0 + g * g))(_ag_separation(_ag(y, p), False)),
)


def _ag_kendall_w(corrected):
    def metric(y_true, y_pred):
        mat = _ag(y_true, y_pred)
        n, m = mat.shape
        ranks = np.column_stack([stats.rankdata(mat[:, j]) for j in range(m)])
        totals = ranks.sum(axis=1)
        s = float(np.sum((totals - totals.mean()) ** 2))
        ties = 0.0
        if corrected:
            for j in range(m):
                _, counts = np.unique(mat[:, j], return_counts=True)
                ties += float(np.sum(counts**3 - counts))
        denominator = m**2 * (n**3 - n) - m * ties
        return 12.0 * s / denominator if denominator else 0.0

    return metric


add("kendall_w", "ratings", _ag_kendall_w(False))
add("kendall_w_corrected", "ratings", _ag_kendall_w(True))


def _ag_rwg(mat, item=0):
    values = mat[:, item]
    expected = (max(np.unique(mat).size, 2) ** 2 - 1) / 12.0
    return 1.0 - float(np.var(values, ddof=1)) / expected if expected else 0.0


add("rwg", "ratings", lambda y, p: _ag_rwg(_ag(y, p)))
add(
    "rwg_j",
    "ratings",
    lambda y, p: float(np.mean([_ag_rwg(_ag(y, p), i) for i in range(_ag(y, p).shape[1])])),
)
add(
    "awg",
    "ratings",
    lambda y, p: float(np.mean([_ag_rwg(_ag(y, p), i) for i in range(_ag(y, p).shape[1])])),
)
add(
    "adm",
    "ratings",
    lambda y, p: float(np.mean(np.abs(_ag(y, p) - _ag(y, p).mean(axis=1, keepdims=True)))),
)


def _ag_lambda(y_true, y_pred):
    mat = _ag(y_true, y_pred)
    a, b = mat[:, 0], mat[:, 1]
    _, counts = np.unique(b, return_counts=True)
    base = float(a.size - counts.max())
    modal = np.array([np.bincount(b[a == value].astype(int)).argmax() for value in np.unique(a)])
    error = float(
        sum(
            np.sum(a == value) - np.sum(b[a == value] == modal[i])
            for i, value in enumerate(np.unique(a))
        )
    )
    return (base - error) / base if base else 0.0


def _ag_tau(y_true, y_pred):
    mat = _ag(y_true, y_pred)
    a, b = mat[:, 0], mat[:, 1]
    _, counts = np.unique(b, return_counts=True)
    base = 1.0 - float(np.sum((counts / b.size) ** 2))
    conditional = 0.0
    for value in np.unique(a):
        sub = b[a == value]
        _, sub_counts = np.unique(sub, return_counts=True)
        conditional += (sub.size / b.size) * (1.0 - float(np.sum((sub_counts / sub.size) ** 2)))
    return (base - conditional) / base if base else 0.0


def _ag_std_pairwise(y_true, y_pred):
    mat = _ag(y_true, y_pred)
    values = [_ag_kappa(mat[:, [i, j]]) for i, j in combinations(range(mat.shape[1]), 2)]
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


add("std_pairwise_kappa", "ratings", _ag_std_pairwise)
add("goodman_kruskal_lambda", "ratings", _ag_lambda)
add("goodman_kruskal_tau", "ratings", _ag_tau)


# ---------------------------------------------------------------------------
# Information: entropy, dependence, complexity and divergence
#
# The `discrete` fixture is two integer sequences over {0..4}.  Entropies are
# taken over the empirical symbol distribution.  The divergence metrics read
# the signal itself as an unnormalised mass function (|x| / sum |x|), which is
# the convention this family uses, and floor the denominator at 1e-12 so a zero
# bin gives a finite number rather than an infinity.
# ---------------------------------------------------------------------------
I_EPS = 1e-12


def _i_tag_alpha(value):
    tag = str(value).replace(".", "_")
    return tag[:-2] if tag.endswith("_0") else tag


def _i_pair(y_true, y_pred):
    a = np.asarray(y_true).ravel()
    b = np.asarray(y_pred).ravel()
    n = min(a.size, b.size)
    return a[:n], b[:n]


def _i_counts(values):
    _, counts = np.unique(np.asarray(values).ravel(), return_counts=True)
    return counts.astype(float)


def _i_probs(values):
    counts = _i_counts(values)
    return counts / counts.sum()


def _i_entropy_bits(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def _i_entropy(values):
    return _i_entropy_bits(_i_probs(values))


def _i_entropy_nats(values):
    return _i_entropy(values) * math.log(2.0)


def _i_states(values):
    return int(np.unique(np.asarray(values).ravel()).size)


def _i_joint_matrix(a, b):
    _, ia = np.unique(np.asarray(a).ravel(), return_inverse=True)
    _, ib = np.unique(np.asarray(b).ravel(), return_inverse=True)
    joint = np.zeros((ia.max() + 1, ib.max() + 1))
    np.add.at(joint, (ia, ib), 1.0)
    return joint / joint.sum()


def _i_joint_entropy(a, b):
    return _i_entropy_bits(_i_joint_matrix(a, b).ravel())


def _i_mi(a, b):
    return _i_entropy(a) + _i_entropy(b) - _i_joint_entropy(a, b)


def _i_cond(x, y):
    """H(y | x) - the argument order the library documents for `_conditional`."""
    return _i_joint_entropy(x, y) - _i_entropy(x)


def _i_joint_multi(*arrays):
    stacked = np.stack([np.asarray(a).ravel() for a in arrays], axis=1)
    _, counts = np.unique(stacked, axis=0, return_counts=True)
    counts = counts.astype(float)
    return _i_entropy_bits(counts / counts.sum())


# --- entropy ---------------------------------------------------------------
add("collision_entropy", "discrete", lambda y, p: -math.log2(float(np.sum(_i_probs(y) ** 2))))
add("min_entropy", "discrete", lambda y, p: -math.log2(float(_i_probs(y).max())))
add(
    "shannon_index",
    "discrete",
    lambda y, p: float(2.0 ** _i_entropy(y)),
)


def _i_renyi(values, alpha):
    p = _i_probs(values)
    return float(np.log2(np.sum(p**alpha)) / (1.0 - alpha))


for _alpha in (0.5, 2, 3, 4):
    add(
        f"renyi_entropy_{_i_tag_alpha(_alpha)}",
        "discrete",
        lambda y, p, a=_alpha: _i_renyi(y, a),
    )


def _i_tsallis(values, q):
    p = _i_probs(values)
    return float((1.0 - np.sum(p**q)) / (q - 1.0))


for _q in (0.5, 2, 3):
    add(
        f"tsallis_entropy_{_i_tag_alpha(_q)}",
        "discrete",
        lambda y, p, q=_q: _i_tsallis(y, q),
    )

add(
    "shannon_evenness",
    "discrete",
    lambda y, p: _i_entropy(y) / math.log2(max(_i_states(y), 2)),
)
add(
    "pielou_evenness",
    "discrete",
    lambda y, p: _i_entropy(y) / math.log2(max(_i_states(y), 2)),
)
add(
    "redundancy",
    "discrete",
    lambda y, p: 1.0 - _i_entropy(y) / math.log2(max(_i_states(y), 2)),
)
add(
    "entropy_deficit",
    "discrete",
    lambda y, p: math.log2(max(_i_states(y), 1)) - _i_entropy(y),
)
add("berger_parker_index", "discrete", lambda y, p: float(_i_probs(y).max()))
add("simpson_index", "discrete", lambda y, p: float(1.0 - np.sum(_i_probs(y) ** 2)))
add(
    "margalef_richness",
    "discrete",
    lambda y, p: (_i_states(y) - 1) / math.log(max(np.asarray(y).size, 2)),
)
add(
    "menhinick_richness",
    "discrete",
    lambda y, p: _i_states(y) / math.sqrt(max(np.asarray(y).size, 1)),
)

# --- dependence ------------------------------------------------------------
add(
    "entropy_rate",
    "discrete",
    lambda y, p: (lambda a: _i_entropy(a) - _i_mi(a[:-1], a[1:]))(_i_pair(y, p)[0]),
)
add(
    "uncertainty_coefficient",
    "discrete",
    lambda y, p: (lambda a, b: (_i_entropy(b) - _i_cond(a, b)) / _i_entropy(b))(*_i_pair(y, p)),
)
add(
    "uncertainty_coefficient_symmetric",
    "discrete",
    lambda y, p: (lambda a, b: 2.0 * _i_mi(a, b) / (_i_entropy(a) + _i_entropy(b)))(*_i_pair(y, p)),
)


def _i_lambda(y_true, y_pred):
    a, b = _i_pair(y_true, y_pred)
    counts = _i_counts(b)
    base = a.size - counts.max()
    error = 0.0
    for value in np.unique(a):
        sub = b[a == value]
        error += sub.size - _i_counts(sub).max()
    return float((base - error) / base) if base else 0.0


add("lambda_symmetric_information", "discrete", _i_lambda)
add(
    "normalized_mutual_information",
    "discrete",
    lambda y, p: (lambda a, b: _i_mi(a, b) / max(_i_entropy(a), _i_entropy(b)))(*_i_pair(y, p)),
)
add(
    "nmi_max",
    "discrete",
    lambda y, p: (lambda a, b: _i_mi(a, b) / max(_i_entropy(a), _i_entropy(b)))(*_i_pair(y, p)),
)
add(
    "nmi_arithmetic",
    "discrete",
    lambda y, p: (lambda a, b: 2.0 * _i_mi(a, b) / (_i_entropy(a) + _i_entropy(b)))(*_i_pair(y, p)),
)
add(
    "nmi_geometric",
    "discrete",
    lambda y, p: (lambda a, b: _i_mi(a, b) / math.sqrt(_i_entropy(a) * _i_entropy(b)))(
        *_i_pair(y, p)
    ),
)
add(
    "nmi_min",
    "discrete",
    lambda y, p: (lambda a, b: _i_mi(a, b) / min(_i_entropy(a), _i_entropy(b)))(*_i_pair(y, p)),
)


def _i_ami(y_true, y_pred):
    a, b = _i_pair(y_true, y_pred)
    mi = _i_mi(a, b)
    expected = (_i_states(a) - 1) * (_i_states(b) - 1) / (2.0 * a.size * math.log(2.0))
    return float((mi - expected) / (max(_i_entropy(a), _i_entropy(b)) - expected))


add("adjusted_mutual_information", "discrete", _i_ami)
add("adjusted_mutual_information_nmi", "discrete", _i_ami)
add(
    "mutual_information_ratio",
    "discrete",
    lambda y, p: (lambda a, b: _i_mi(a, b) / _i_entropy(b))(*_i_pair(y, p)),
)
add(
    "info_variation",
    "discrete",
    lambda y, p: max(
        (lambda a, b: _i_entropy(a) + _i_entropy(b) - 2.0 * _i_mi(a, b))(*_i_pair(y, p)),
        0.0,
    ),
)
add(
    "total_correlation",
    "discrete",
    lambda y, p: max(
        (lambda a, b: _i_mi(a, b))(*_i_pair(y, p)),
        0.0,
    ),
)


def _i_interaction(y_true, y_pred):
    a, b = _i_pair(y_true, y_pred)
    return _i_joint_entropy(a, b) - _i_cond(a, b) - _i_cond(b, a)


add("dual_total_correlation", "discrete", lambda y, p: max(_i_interaction(y, p), 0.0))
add("interaction_information", "discrete", _i_interaction)
add("co_information", "discrete", _i_interaction)
add(
    "redundancy_measure",
    "discrete",
    lambda y, p: (lambda a, b: 0.5 * (_i_entropy(a) + _i_entropy(b)) - _i_cond(a, b))(
        *_i_pair(y, p)
    ),
)
add(
    "synergy",
    "discrete",
    lambda y, p: (lambda a, b: _i_joint_entropy(a, b) - max(_i_entropy(a), _i_entropy(b)))(
        *_i_pair(y, p)
    ),
)


def _i_cmi(y_true, y_pred):
    a, b = _i_pair(y_true, y_pred)
    return (
        _i_joint_multi(b[1:], a[:-1])
        - _i_entropy(a[:-1])
        - _i_joint_multi(b[1:], a[1:], a[:-1])
        + _i_joint_multi(a[1:], a[:-1])
    )


def _i_cmi_lag(y_true, y_pred):
    a, b = _i_pair(y_true, y_pred)
    return (
        _i_joint_multi(b[1:], b[:-1])
        - _i_entropy(b[:-1])
        - _i_joint_multi(b[1:], a[:-1], b[:-1])
        + _i_joint_multi(a[:-1], b[:-1])
    )


add("conditional_mutual_information", "discrete", _i_cmi)
add("conditional_mutual_information_lag1", "discrete", _i_cmi_lag)
add("transfer_entropy_lag1", "discrete", _i_cmi_lag)


def _i_transfer_lag2(y_true, y_pred):
    a, b = _i_pair(y_true, y_pred)
    return (
        _i_joint_multi(b[2:], b[:-2])
        - _i_entropy(b[:-2])
        - _i_joint_multi(b[2:], a[:-2], b[:-2])
        + _i_joint_multi(a[:-2], b[:-2])
    )


add("transfer_entropy_lag2", "discrete", _i_transfer_lag2)
for _lag in (1, 2, 3):
    add(
        f"mutual_information_lag{_lag}",
        "discrete",
        lambda y, p, k=_lag: _i_mi(_i_pair(y, p)[1][k:], _i_pair(y, p)[0][:-k]),
    )
add(
    "gaussian_mutual_information",
    "discrete",
    lambda y, p: (
        lambda a, b: (
            -0.5 * math.log2(1.0 - float(np.corrcoef(a.astype(float), b.astype(float))[0, 1]) ** 2)
        )
    )(*_i_pair(y, p)),
)


def _i_rank(values):
    return stats.rankdata(np.asarray(values).ravel())


add(
    "copula_entropy",
    "discrete",
    lambda y, p: (
        lambda a, b: -0.5 * math.log2(1.0 - float(np.corrcoef(_i_rank(a), _i_rank(b))[0, 1]) ** 2)
    )(*_i_pair(y, p)),
)


def _i_pmi(y_true, y_pred):
    a, b = _i_pair(y_true, y_pred)
    joint = _i_joint_matrix(a, b)
    outer = np.outer(joint.sum(axis=1), joint.sum(axis=0))
    mask = joint > 0
    return np.log2(joint[mask] / outer[mask])


add("pointwise_mutual_information_mean", "discrete", lambda y, p: float(np.mean(_i_pmi(y, p))))
add("pointwise_mutual_information_max", "discrete", lambda y, p: float(np.max(_i_pmi(y, p))))
add("pointwise_mutual_information_std", "discrete", lambda y, p: float(np.std(_i_pmi(y, p))))
add(
    "information_gain_ratio",
    "discrete",
    lambda y, p: (
        lambda a, b: (_i_entropy(b) - (_i_joint_entropy(a, b) - _i_entropy(a))) / _i_entropy(b)
    )(*_i_pair(y, p)),
)
add(
    "symmetric_uncertainty",
    "discrete",
    lambda y, p: (lambda a, b: 2.0 * _i_mi(a, b) / (_i_entropy(a) + _i_entropy(b)))(*_i_pair(y, p)),
)


# --- complexity ------------------------------------------------------------
def _i_lz(values):
    a = np.asarray(values).ravel()
    binary = (a > np.median(a)).astype(int)
    text = "".join(str(v) for v in binary)
    if not text:
        return 0.0
    i, length, complexity = 0, 1, 1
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
    return float(complexity * math.log2(max(len(text), 2)) / max(len(text), 1))


add("lempel_ziv_complexity", "discrete", lambda y, p: _i_lz(y))


def _i_phi(values, m, r):
    values = np.asarray(values, dtype=float).ravel()
    if values.size <= m:
        return 0.0
    templates = np.array([values[i : i + m] for i in range(values.size - m + 1)])
    count = 0
    for i in range(templates.shape[0]):
        count += int(np.sum(np.max(np.abs(templates - templates[i]), axis=1) <= r))
    return float(count / templates.shape[0] ** 2)


def _i_sampen(values):
    values = np.asarray(values, dtype=float).ravel()
    if values.size < 20:
        return 0.0
    r = 0.2 * float(np.std(values))
    if r <= 0:
        return 0.0
    b = _i_phi(values, 2, r)
    a = _i_phi(values, 3, r)
    if a <= 0 or b <= 0:
        return 0.0
    return float(-math.log(a / b))


add("sample_entropy", "discrete", lambda y, p: _i_sampen(y))


def _i_apen(values):
    values = np.asarray(values, dtype=float).ravel()
    if values.size < 20:
        return 0.0
    r = 0.2 * float(np.std(values))
    if r <= 0:
        return 0.0
    return float(_i_phi(values, 2, r) - _i_phi(values, 3, r))


add("approximate_entropy", "discrete", lambda y, p: _i_apen(y))


def _i_perm(values):
    values = np.asarray(values, dtype=float).ravel()
    m = 3
    if values.size < m + 2:
        return 0.0
    patterns = [tuple(np.argsort(values[i : i + m])) for i in range(values.size - m + 1)]
    counts = np.unique(np.array(patterns), axis=0, return_counts=True)[1].astype(float)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)) / math.log2(math.factorial(m)))


add("permutation_entropy", "discrete", lambda y, p: _i_perm(y))


def _i_spectral(values):
    values = np.asarray(values, dtype=float).ravel()
    if values.size < 4:
        return 0.0
    spectrum = np.abs(np.fft.rfft(values - values.mean())) ** 2
    total = spectrum.sum()
    if total <= 0:
        return 0.0
    p = spectrum / total
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)) / math.log2(p.size))


add("spectral_entropy", "discrete", lambda y, p: _i_spectral(y))


def _i_svd(values):
    values = np.asarray(values, dtype=float).ravel()
    if values.size < 4:
        return 0.0
    window = max(2, min(values.size // 2, 20))
    matrix = np.array([values[i : i + window] for i in range(values.size - window + 1)])
    energy = np.linalg.svd(matrix, compute_uv=False) ** 2
    total = energy.sum()
    if total <= 0:
        return 0.0
    p = energy / total
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)) / math.log2(p.size))


add("singular_value_entropy", "discrete", lambda y, p: _i_svd(y))


def _i_fisher(values):
    values = np.asarray(values, dtype=float).ravel()
    if values.size < 3:
        return 0.0
    counts, _ = np.histogram(values, bins=min(20, max(3, values.size // 5)))
    p = counts.astype(float) / counts.sum()
    return float(np.sum(np.diff(p) ** 2 / np.maximum(p[:-1], I_EPS)))


add("fisher_information", "discrete", lambda y, p: _i_fisher(y))


# --- divergence ------------------------------------------------------------
def _i_masses(y_true, y_pred):
    a, b = _i_pair(y_true, y_pred)
    p = np.abs(a.astype(float))
    q = np.abs(b.astype(float))
    n = min(p.size, q.size)
    p, q = p[:n] / p[:n].sum(), q[:n] / q[:n].sum()
    return p, q


def _i_kl(p, q):
    mask = p > 0
    return float(np.sum(p[mask] * np.log2(p[mask] / np.maximum(q[mask], I_EPS))))


add(
    "cross_entropy",
    "discrete",
    lambda y, p: float(
        -np.sum(_i_masses(y, p)[0] * np.log2(np.maximum(_i_masses(y, p)[1], I_EPS)))
    ),
)
add(
    "cross_entropy_nats",
    "discrete",
    lambda y, p: (
        float(-np.sum(_i_masses(y, p)[0] * np.log2(np.maximum(_i_masses(y, p)[1], I_EPS))))
        * math.log(2.0)
    ),
)
add("kl_divergence", "discrete", lambda y, p: _i_kl(*_i_masses(y, p)))
add("kl_divergence_nats", "discrete", lambda y, p: _i_kl(*_i_masses(y, p)) * math.log(2.0))
add("reverse_kl_divergence", "discrete", lambda y, p: _i_kl(*_i_masses(y, p)[::-1]))
add(
    "symmetric_kl", "discrete", lambda y, p: _i_kl(*_i_masses(y, p)) + _i_kl(*_i_masses(y, p)[::-1])
)
add(
    "jeffreys_divergence",
    "discrete",
    lambda y, p: _i_kl(*_i_masses(y, p)) + _i_kl(*_i_masses(y, p)[::-1]),
)


def _i_jsd(y_true, y_pred):
    p, q = _i_masses(y_true, y_pred)
    m = 0.5 * (p + q)
    return float(0.5 * _i_kl(p, m) + 0.5 * _i_kl(q, m))


add("jensen_shannon_divergence", "discrete", _i_jsd)
add("jensen_shannon_divergence_nats", "discrete", lambda y, p: _i_jsd(y, p) * math.log(2.0))
add("js_capacity", "discrete", lambda y, p: 1.0 - _i_jsd(y, p))


def _i_renyi_div(y_true, y_pred, alpha):
    p, q = _i_masses(y_true, y_pred)
    value = np.sum(p**alpha * np.maximum(q, I_EPS) ** (1.0 - alpha))
    return float(np.log2(max(value, I_EPS)) / (alpha - 1.0))


for _alpha in (0.5, 2, 3):
    add(
        f"renyi_divergence_{_i_tag_alpha(_alpha)}",
        "discrete",
        lambda y, p, a=_alpha: _i_renyi_div(y, p, a),
    )


def _i_tsallis_div(y_true, y_pred, q_order):
    p, q = _i_masses(y_true, y_pred)
    return float(
        (np.sum(p**q_order * np.maximum(q, I_EPS) ** (1.0 - q_order)) - 1.0) / (q_order - 1.0)
    )


for _q in (0.5, 2):
    add(
        f"tsallis_divergence_{_i_tag_alpha(_q)}",
        "discrete",
        lambda y, p, q=_q: _i_tsallis_div(y, p, q),
    )


def _i_alpha_div(y_true, y_pred, alpha=0.5):
    p, q = _i_masses(y_true, y_pred)
    value = np.sum(p ** ((1.0 + alpha) / 2.0) * q ** ((1.0 - alpha) / 2.0))
    return float(4.0 / (1.0 - alpha**2) * (1.0 - value))


add("alpha_divergence", "discrete", _i_alpha_div)


def _i_beta_div(y_true, y_pred, beta=2.0):
    p, q = _i_masses(y_true, y_pred)
    return float((np.sum(p**beta) - np.sum(q**beta)) / beta)


add("beta_divergence", "discrete", _i_beta_div)
add(
    "chi_square_divergence",
    "discrete",
    lambda y, p: float(
        np.sum(
            (_i_masses(y, p)[0] - _i_masses(y, p)[1]) ** 2 / np.maximum(_i_masses(y, p)[0], I_EPS)
        )
    ),
)
add(
    "f_divergence_chi",
    "discrete",
    lambda y, p: float(
        np.sum(
            (_i_masses(y, p)[0] - _i_masses(y, p)[1]) ** 2 / np.maximum(_i_masses(y, p)[0], I_EPS)
        )
    ),
)
add(
    "info_total_variation",
    "discrete",
    lambda y, p: float(0.5 * np.sum(np.abs(_i_masses(y, p)[0] - _i_masses(y, p)[1]))),
)
add(
    "hellinger_information",
    "discrete",
    lambda y, p: float(
        np.sqrt(np.sum((np.sqrt(_i_masses(y, p)[0]) - np.sqrt(_i_masses(y, p)[1])) ** 2))
        / math.sqrt(2.0)
    ),
)
add(
    "bhattacharyya_coefficient",
    "discrete",
    lambda y, p: float(np.sum(np.sqrt(_i_masses(y, p)[0] * _i_masses(y, p)[1]))),
)
add("f_divergence_kl", "discrete", lambda y, p: _i_kl(*_i_masses(y, p)))
add(
    "f_divergence_hellinger",
    "discrete",
    lambda y, p: float(np.sum((np.sqrt(_i_masses(y, p)[0]) - np.sqrt(_i_masses(y, p)[1])) ** 2)),
)
add(
    "wasserstein_information",
    "discrete",
    lambda y, p: float(
        np.sum(np.abs(np.cumsum(_i_masses(y, p)[0]) - np.cumsum(_i_masses(y, p)[1])))
    ),
)
add(
    "max_divergence",
    "discrete",
    lambda y, p: float(np.max(np.abs(_i_masses(y, p)[0] - _i_masses(y, p)[1]))),
)


# ---------------------------------------------------------------------------
# Classification: per-class counts and the aggregation variants
#
# Every one-vs-rest coefficient is rebuilt from a confusion table instead of
# reusing the library's aggregation helper, so a wrong average changes the
# number here too.
# ---------------------------------------------------------------------------
def _c_table(y_true, y_pred):
    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()
    labels = np.union1d(np.unique(yt), np.unique(yp))
    tp = np.array([np.sum((yt == c) & (yp == c)) for c in labels], dtype=float)
    fp = np.array([np.sum((yt != c) & (yp == c)) for c in labels], dtype=float)
    fn = np.array([np.sum((yt == c) & (yp != c)) for c in labels], dtype=float)
    tn = np.array([np.sum((yt != c) & (yp != c)) for c in labels], dtype=float)
    support = np.array([np.sum(yt == c) for c in labels], dtype=float)
    return labels, tp, fp, fn, tn, support


def _c_stat(tp, fp, fn, tn, stat):
    stat = {"false_positive_rate": "fpr", "false_negative_rate": "fnr"}.get(stat, stat)
    if stat == "precision":
        return tp / np.maximum(tp + fp, 1e-12)
    if stat == "recall":
        return tp / np.maximum(tp + fn, 1e-12)
    if stat == "specificity":
        return tn / np.maximum(tn + fp, 1e-12)
    if stat == "npv":
        return tn / np.maximum(tn + fn, 1e-12)
    if stat == "fpr":
        return fp / np.maximum(fp + tn, 1e-12)
    if stat == "fnr":
        return fn / np.maximum(fn + tp, 1e-12)
    if stat == "f1":
        return 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)
    if stat == "dice":
        return 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)
    raise ValueError(stat)


def _c_agg(y_true, y_pred, stat, average):
    _, tp, fp, fn, tn, support = _c_table(y_true, y_pred)
    if average == "micro":
        return float(
            _c_stat(
                np.array([tp.sum()]),
                np.array([fp.sum()]),
                np.array([fn.sum()]),
                np.array([tn.sum()]),
                stat,
            )[0]
        )
    values = _c_stat(tp, fp, fn, tn, stat)
    if average == "macro":
        return float(np.mean(values))
    if average == "weighted":
        total = float(support.sum())
        return float(np.sum(values * support) / total) if total > 0 else float(np.mean(values))
    raise ValueError(average)


for _average in ("macro", "micro", "weighted"):
    add(f"dice_{_average}", "labels", lambda y, p, a=_average: _c_agg(y, p, "dice", a))


def _c_fixed(y_true, y_pred, stat, which):
    _, tp, fp, fn, tn, support = _c_table(y_true, y_pred)
    values = _c_stat(tp, fp, fn, tn, stat)
    index = int(np.argmin(support) if which == "minority" else np.argmax(support))
    return float(values[index])


for _stat in ("f1", "precision", "recall"):
    for _which in ("minority", "majority"):
        add(
            f"{_stat}_{_which}_class",
            "labels",
            lambda y, p, s=_stat, w=_which: _c_fixed(y, p, s, w),
        )

for _stat in (
    "false_negative_rate",
    "false_positive_rate",
    "npv",
    "specificity",
):
    _name = _stat
    for _average in ("micro", "weighted"):
        add(
            f"{_name}_{_average}",
            "labels",
            lambda y, p, s=_stat, a=_average: _c_agg(y, p, s, a),
        )


def _c_dominance(y_true, y_pred):
    labels, tp, fp, fn, tn, _ = _c_table(y_true, y_pred)
    pos = int(np.where(labels == 1)[0][0]) if 1 in labels else len(labels) - 1
    recall = _c_stat(tp, fp, fn, tn, "recall")[pos]
    fpr = _c_stat(tp, fp, fn, tn, "fpr")[pos]
    return float(recall - fpr)


add("dominance", "labels", _c_dominance)


def _c_index_balanced(y_true, y_pred):
    _, tp, fp, fn, tn, support = _c_table(y_true, y_pred)
    present = support > 0
    recall = _c_stat(tp, fp, fn, tn, "recall")[present]
    specificity = _c_stat(tp, fp, fn, tn, "specificity")[present]
    return float(np.mean((1.0 + (recall - specificity)) * recall * specificity))


add("index_balanced_accuracy", "labels", _c_index_balanced)


# ---------------------------------------------------------------------------
# Ranking and regression: curves, partial areas and residual summaries
# ---------------------------------------------------------------------------
def _rk_rel(y_true, y_pred):
    yt = np.asarray(y_true).ravel()
    return (yt == (1 if 1 in np.unique(yt) else np.unique(yt)[-1])).astype(float)


def _rk_curves(y_true, y_pred):
    rel = _rk_rel(y_true, y_pred)
    ys = np.asarray(y_pred, dtype=float).ravel()
    order = np.argsort(-ys, kind="mergesort")
    rel = rel[order]
    tp = np.cumsum(rel)
    fp = np.cumsum(1.0 - rel)
    tpr = np.r_[0.0, tp / max(rel.sum(), 1.0)]
    fpr = np.r_[0.0, fp / max((1.0 - rel).sum(), 1.0)]
    precision = np.r_[1.0, tp / np.maximum(tp + fp, 1e-12)]
    recall = np.r_[0.0, tp / max(tp[-1] if tp.size else 0.0, 1.0)]
    return tpr, fpr, precision, recall


def _rk_partial(y_true, y_pred, max_fpr):
    tpr, fpr, _, _ = _rk_curves(y_true, y_pred)
    keep = fpr <= max_fpr
    if keep.sum() < 2:
        return 0.0
    return float(np.trapezoid(tpr[keep], fpr[keep]) / max_fpr)


add("partial_auc_fpr_10", "scores", lambda y, p: _rk_partial(y, p, 0.10))
add("partial_auc_fpr_20", "scores", lambda y, p: _rk_partial(y, p, 0.20))
add(
    "pr_auc",
    "scores",
    lambda y, p: float(np.trapezoid(_rk_curves(y, p)[2], _rk_curves(y, p)[3])),
)


def _rk_auc(y_true, y_pred):
    rel = _rk_rel(y_true, y_pred)
    ys = np.asarray(y_pred, dtype=float).ravel()
    ranks = stats.rankdata(ys)
    n_pos = rel.sum()
    n_neg = rel.size - n_pos
    return float((ranks[rel == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


add("gini_coefficient", "scores", lambda y, p: 2.0 * _rk_auc(y, p) - 1.0)
add(
    "ks_statistic",
    "scores",
    lambda y, p: float(np.max(np.abs(_rk_curves(y, p)[0] - _rk_curves(y, p)[1]))),
)


def _reg_pair(y_true, y_pred):
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    n = min(yt.size, yp.size)
    return yt[:n], yp[:n]


def _reg_residuals(y_true, y_pred):
    yt, yp = _reg_pair(y_true, y_pred)
    return yp - yt


add("variance_of_residuals", "continuous", lambda y, p: float(np.var(_reg_residuals(y, p))))
add(
    "std_of_residuals",
    "continuous",
    lambda y, p: float(np.sqrt(np.var(_reg_residuals(y, p)))),
)
add(
    "median_bias_error",
    "continuous",
    lambda y, p: float(np.median(_reg_residuals(y, p))),
)
add(
    "median_ape",
    "continuous",
    lambda y, p: float(
        np.median(np.abs(_reg_residuals(y, p)) / np.maximum(np.abs(_reg_pair(y, p)[0]), 1e-8))
    ),
)
add(
    "median_absolute_error_relative_to_median",
    "continuous",
    lambda y, p: float(
        np.median(np.abs(_reg_pair(y, p)[0] - _reg_pair(y, p)[1]))
        / np.median(np.abs(_reg_pair(y, p)[0]))
    ),
)
add(
    "median_ae_over_iqr",
    "continuous",
    lambda y, p: float(
        np.median(np.abs(_reg_pair(y, p)[0] - _reg_pair(y, p)[1]))
        / np.subtract(*np.percentile(_reg_pair(y, p)[0], [75, 25]))
    ),
)
add(
    "normalized_rmse_range",
    "continuous",
    lambda y, p: float(
        np.sqrt(np.mean(_reg_residuals(y, p) ** 2))
        / (np.max(_reg_pair(y, p)[0]) - np.min(_reg_pair(y, p)[0]))
    ),
)
add(
    "rmse_over_iqr",
    "continuous",
    lambda y, p: float(
        np.sqrt(np.mean(_reg_residuals(y, p) ** 2))
        / np.subtract(*np.percentile(_reg_pair(y, p)[0], [75, 25]))
    ),
)


def _reg_magnitude(y_true):
    return np.abs(np.asarray(y_true, dtype=float).ravel()) + 1e-12


add(
    "rmse_weighted_by_actual",
    "continuous",
    lambda y, p: float(
        np.sqrt(np.sum(_reg_magnitude(y) * _reg_residuals(y, p) ** 2) / np.sum(_reg_magnitude(y)))
    ),
)


def _reg_r2_weighted(y_true, y_pred):
    yt, yp = _reg_pair(y_true, y_pred)
    w = _reg_magnitude(yt)
    mean = np.sum(w * yt) / np.sum(w)
    total = np.sum(w * (yt - mean) ** 2)
    if total <= 0:
        return 1.0 if np.allclose(yt, yp) else 0.0
    return float(1.0 - np.sum(w * (yt - yp) ** 2) / total)


add("r2_weighted_by_actual", "continuous", _reg_r2_weighted)


def _reg_smooth_l1(y_true, y_pred, beta=1.0):
    diff = np.abs(_reg_residuals(y_true, y_pred))
    return float(np.mean(np.where(diff <= beta, 0.5 * diff**2, beta * (diff - 0.5 * beta))))


add("smooth_l1_loss", "continuous", _reg_smooth_l1)


def _reg_tweedie(y_true, y_pred, power=0.5):
    yt, yp = _reg_pair(y_true, y_pred)
    if np.any(yp <= 0) or np.any(yt < 0):
        return float("nan")
    term = (
        yt ** (2 - power) / ((1 - power) * (2 - power))
        - yt * yp ** (1 - power) / (1 - power)
        + yp ** (2 - power) / (2 - power)
    )
    return float(2.0 * np.mean(term))


add("tweedie_deviance_p0_5", "continuous", _reg_tweedie)


def _reg_jarque_bera(y_true, y_pred):
    values = _reg_residuals(y_true, y_pred)
    n = values.size
    centered = values - values.mean()
    m2 = np.mean(centered**2)
    if m2 <= 0:
        return 0.0
    skew = np.mean(centered**3) / m2**1.5
    kurt = np.mean(centered**4) / m2**2 - 3.0
    return float(n / 6.0 * (skew**2 + kurt**2 / 4.0))


add("jarque_bera_statistic", "continuous", _reg_jarque_bera)


def _reg_shapiro_francia(y_true, y_pred):
    values = np.sort(_reg_residuals(y_true, y_pred))
    n = values.size
    if n < 3:
        return 0.0
    positions = [(i - 0.375) / (n + 0.25) for i in range(1, n + 1)]
    expected = np.array([stats.norm.ppf(p) for p in positions])
    denominator = float(np.sum((values - values.mean()) ** 2))
    if denominator <= 0:
        return 1.0
    return float(np.sum(expected * values) ** 2 / (denominator * np.sum(expected**2)))


add("shapiro_francia_statistic", "continuous", _reg_shapiro_francia)


# ---------------------------------------------------------------------------
# Distance: the binary set coefficients on two label vectors
#
# A label pair is two subsets of the sample index, so the 2x2 table is
# a = both, b = truth only, c = prediction only, d = neither, n = a + b + c + d.
# The reference builds that table from the two vectors; it never imports the
# library's own `_sets`.
# ---------------------------------------------------------------------------
def _set_cells(y_true, y_pred):
    truth = np.asarray(y_true).ravel() != 0
    pred = np.asarray(y_pred).ravel() != 0
    return (
        int(np.sum(truth & pred)),
        int(np.sum(truth & ~pred)),
        int(np.sum(~truth & pred)),
        int(np.sum(~truth & ~pred)),
    )


def _set_dist(y_true, y_pred, similarity):
    a, b, c, d = _set_cells(y_true, y_pred)
    return float(1.0 - similarity(a, b, c, d))


_SET_SIMS = {
    "jaccard_set_distance": lambda a, b, c, d: a / (a + b + c),
    "tanimoto_set_distance": lambda a, b, c, d: a / (a + b + c),
    "dice_set_distance": lambda a, b, c, d: 2 * a / (2 * a + b + c),
    "sorensen_set_distance": lambda a, b, c, d: 2 * a / (2 * a + b + c),
    "overlap_set_distance": lambda a, b, c, d: a / min(a + b, a + c),
    "cosine_set_distance": lambda a, b, c, d: a / math.sqrt((a + b) * (a + c)),
    "ochiai_set_distance": lambda a, b, c, d: a / math.sqrt((a + b) * (a + c)),
    "tversky_set_distance": lambda a, b, c, d: a / (a + b + c),
    "kulczynski_set_distance": lambda a, b, c, d: 0.5 * (a / (a + b) + a / (a + c)),
    "driver_kroeber_set_distance": lambda a, b, c, d: 0.5 * (a / (a + b) + a / (a + c)),
    "mountford_set_distance": lambda a, b, c, d: (
        2 * a / (2 * (a + b) * (a + c) - (2 * a + b + c) * a)
    ),
    "russell_rao_set_distance": lambda a, b, c, d: a / (a + b + c + d),
    "baroni_urbani_buser_set_distance": lambda a, b, c, d: (
        (math.sqrt(a * d) + a) / (math.sqrt(a * d) + a + b + c)
    ),
    "braun_blanquet_set_distance": lambda a, b, c, d: a / max(a + b, a + c),
    "sokal_sneath_set_distance": lambda a, b, c, d: a / (a + 2 * (b + c)),
}

for _set_name, _set_sim in _SET_SIMS.items():
    add(_set_name, "labels", lambda y, p, s=_set_sim: _set_dist(y, p, s))


# ---------------------------------------------------------------------------
# Statistics: the descriptive, association and effect-size measures
# described in the module docstring, rebuilt from NumPy/SciPy primitives.
#
# The two "vectors" arguments are read the way the contract reads them: the
# first vector is the sample for every one-variable measure, the pair for every
# association measure.  Pair counting is done with an explicit O(n^2) loop so
# that concordant, discordant and tied pairs are counted independently of the
# library's accumulator.
# ---------------------------------------------------------------------------
def _st_corr(x, y):
    return float(np.corrcoef(np.asarray(x, float), np.asarray(y, float))[0, 1])


def _st_pairs(a, b):
    conc = disc = tie_a = tie_b = 0.0
    for i in range(a.size - 1):
        da = a[i + 1 :] - a[i]
        db = b[i + 1 :] - b[i]
        conc += float(np.sum((da * db) > 0))
        disc += float(np.sum((da * db) < 0))
        tie_a += float(np.sum((da == 0) & (db != 0)))
        tie_b += float(np.sum((db == 0) & (da != 0)))
    return conc, disc, tie_a, tie_b


def _st_split(v):
    return (v > np.median(v)).astype(int)


def _st_table(x, y):
    tab = np.zeros((x.max() + 1, y.max() + 1))
    for i, j in zip(x, y):
        tab[i, j] += 1
    return tab


def _st_binned(v, bins=5):
    cuts = np.percentile(v, np.linspace(0, 100, bins + 1)[1:-1])
    return np.digitize(v, cuts)


def _st_chi2(a, b):
    return stats.chi2_contingency(_st_table(_st_binned(a), _st_binned(b)), correction=False)[0]


def _st_yule(a, b, rooted):
    tab = _st_table(_st_split(a), _st_split(b))
    ad, bc = tab[0, 0] * tab[1, 1], tab[0, 1] * tab[1, 0]
    if rooted:
        return float((math.sqrt(ad) - math.sqrt(bc)) / (math.sqrt(ad) + math.sqrt(bc)))
    return float((ad - bc) / (ad + bc))


def _st_anova(a, b):
    grand = np.concatenate([a, b]).mean()
    between = a.size * (a.mean() - grand) ** 2 + b.size * (b.mean() - grand) ** 2
    within = np.sum((a - a.mean()) ** 2) + np.sum((b - b.mean()) ** 2)
    return between, within, between + within


def _st_median_split_cohens_d(a, b):
    var_pool = ((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2)
    return float((b.mean() - a.mean()) / math.sqrt(var_pool))


def _st_residuals(values, control):
    design = np.column_stack([np.ones_like(control), control])
    beta = np.linalg.lstsq(design, values, rcond=None)[0]
    return values - design @ beta


def _st_multiple_r(a, b):
    design = np.column_stack([np.ones_like(b), b, b**2])
    beta = np.linalg.lstsq(design, a, rcond=None)[0]
    residual = a - design @ beta
    return float(math.sqrt(max(1.0 - np.sum(residual**2) / np.sum((a - a.mean()) ** 2), 0.0)))


def _st_distance_correlation(a, b):
    da = np.abs(a[:, None] - a[None, :])
    db = np.abs(b[:, None] - b[None, :])
    da = da - da.mean(axis=0, keepdims=True) - da.mean(axis=1, keepdims=True) + da.mean()
    db = db - db.mean(axis=0, keepdims=True) - db.mean(axis=1, keepdims=True) + db.mean()
    return float(math.sqrt(np.mean(da * db) / math.sqrt(np.mean(da * da) * np.mean(db * db))))


def _st_hoeffding(a, b):
    n = a.size
    ra, rb = stats.rankdata(a), stats.rankdata(b)
    q = np.array([np.sum((ra <= ra[i]) & (rb <= rb[i])) for i in range(n)], dtype=float)
    d1 = np.sum((q - 1) * (q - 2))
    d2 = np.sum((ra - 1) * (ra - 2) * (rb - 1) * (rb - 2))
    d3 = np.sum((ra - 2) * (rb - 2) * (q - 1))
    return float(
        30.0
        * ((n - 2) * (n - 3) * d1 + d2 - 2.0 * (n - 2) * d3)
        / (n * (n - 1) * (n - 2) * (n - 3) * (n - 4))
    )


def _st_chatterjee(a, b):
    n = a.size
    order = np.argsort(a, kind="mergesort")
    ranks = stats.rankdata(b)[order]
    return float(1.0 - 3.0 * np.sum(np.abs(np.diff(ranks))) / (n * n - 1))


def _st_rank_biserial(a, b):
    group = _st_split(b)
    u = 0.0
    for value in a[group == 1]:
        u += float(np.sum(value > a[group == 0]) + 0.5 * np.sum(value == a[group == 0]))
    n1, n0 = int(group.sum()), a.size - int(group.sum())
    return float(2.0 * u / (n1 * n0) - 1.0)


def _st_gini(a):
    n = a.size
    return float(np.abs(a[:, None] - a[None, :]).sum() / (2.0 * n * n * a.mean()))


def _st_weighted_pearson(a, b):
    w = np.abs(a) + 1e-12
    ma = np.sum(w * a) / w.sum()
    mb = np.sum(w * b) / w.sum()
    cov = np.sum(w * (a - ma) * (b - mb)) / w.sum()
    va = np.sum(w * (a - ma) ** 2) / w.sum()
    vb = np.sum(w * (b - mb) ** 2) / w.sum()
    return float(cov / math.sqrt(va * vb))


def _st_lag_corr(a, b, lag):
    if lag > 0:
        return _st_corr(a[:-lag], b[lag:])
    if lag < 0:
        return _st_corr(a[-lag:], b[:lag])
    return _st_corr(a, b)


for _st_lag in (0, 1, 2, 3, 4, 5, 10, 20, -1, -2, -3, -4, -5):
    _st_suffix = f"minus_{-_st_lag}" if _st_lag < 0 else str(_st_lag)
    add(
        f"cross_correlation_lag_{_st_suffix}",
        "vectors",
        lambda y, p, k=_st_lag: _st_lag_corr(y, p, k),
    )

for _st_lag in (3, 4, 6, 7, 8, 9, 10):
    add(
        f"autocorrelation_lag_{_st_lag}",
        "vectors",
        lambda y, p, k=_st_lag: _st_corr(y[:-k], y[k:]),
    )

for _st_window in (5, 10, 20, 50):
    add(
        f"rolling_correlation_{_st_window}",
        "vectors",
        lambda y, p, w=_st_window: (
            float(np.mean([_st_corr(y[i : i + w], p[i : i + w]) for i in range(0, y.size - w + 1)]))
            if y.size >= w
            else 0.0
        ),
    )


def _st_kendall_tau_a(a, b):
    conc, disc, _, _ = _st_pairs(a, b)
    return float((conc - disc) / (a.size * (a.size - 1) / 2.0))


def _st_gamma(a, b):
    conc, disc, _, _ = _st_pairs(a, b)
    return float((conc - disc) / (conc + disc))


def _st_somers(a, b, tie_index):
    conc, disc, tie_a, tie_b = _st_pairs(a, b)
    ties = tie_a if tie_index == 0 else tie_b
    return float((conc - disc) / (conc + disc + ties))


def _st_lins_concordance(a, b):
    cov = float(np.mean((a - a.mean()) * (b - b.mean())))
    return float(2.0 * cov / (a.var() + b.var() + (a.mean() - b.mean()) ** 2))


def _st_partial(a, b):
    trend = np.arange(a.size, dtype=float)
    return _st_corr(_st_residuals(a, trend), _st_residuals(b, trend))


def _st_semi_partial(a, b):
    return _st_corr(a, _st_residuals(b, np.arange(b.size, dtype=float)))


def _st_winsorized_mean(a, percent):
    low, high = np.percentile(a, [percent, 100 - percent])
    return float(np.mean(np.clip(a, low, high)))


def _st_over_median(a, spread):
    return float(spread(a) / np.median(a))


def _st_cramers_v(a, b):
    k = min(_st_binned(a).max() + 1, _st_binned(b).max() + 1) - 1
    return float(math.sqrt(_st_chi2(a, b) / (a.size * k)))


def _st_tschuprow_t(a, b):
    rows, cols = _st_binned(a).max() + 1, _st_binned(b).max() + 1
    denom = a.size * math.sqrt((rows - 1) * (cols - 1))
    return float(math.sqrt(_st_chi2(a, b) / denom))


def _st_contingency(a, b):
    chi2 = _st_chi2(a, b)
    return float(math.sqrt(chi2 / (chi2 + a.size)))


def _st_biserial(a, b):
    group = _st_split(b)
    share = float(group.mean())
    ordinate = 1.0 / math.sqrt(2.0 * math.pi)
    return float(_st_corr(a, group) * math.sqrt(share * (1.0 - share)) / ordinate)


def _st_anova_summary(a, b):
    return _st_anova(a, b)


_ST_TESTS = {
    "kendall_tau_a": _st_kendall_tau_a,
    "goodman_kruskal_gamma": _st_gamma,
    "somers_d_xy": lambda a, b: _st_somers(a, b, 0),
    "somers_d_yx": lambda a, b: _st_somers(a, b, 1),
    "yule_q": lambda a, b: _st_yule(a, b, False),
    "yule_y": lambda a, b: _st_yule(a, b, True),
    "phi_coefficient": lambda a, b: _st_corr(_st_split(a), _st_split(b)),
    "point_biserial": lambda a, b: _st_corr(a, _st_split(b)),
    "rank_biserial": _st_rank_biserial,
    "biserial_correlation": _st_biserial,
    "eta_squared": lambda a, b: _st_anova(a, b)[0] / _st_anova(a, b)[2],
    "epsilon_squared": lambda a, b: (
        (_st_anova(a, b)[0] - _st_anova(a, b)[1] / (a.size + b.size - 2)) / _st_anova(a, b)[2]
    ),
    "omega_squared": lambda a, b: (
        (_st_anova(a, b)[0] - _st_anova(a, b)[1] / (a.size + b.size - 2))
        / (_st_anova(a, b)[2] + _st_anova(a, b)[1] / (a.size + b.size - 2))
    ),
    "hedges_g": lambda a, b: (
        _st_median_split_cohens_d(a, b) * (1.0 - 3.0 / (4.0 * (a.size + b.size) - 9.0))
    ),
    "lins_concordance": _st_lins_concordance,
    "partial_correlation": _st_partial,
    "semi_partial_correlation": _st_semi_partial,
    "multiple_correlation": _st_multiple_r,
    "distance_correlation": _st_distance_correlation,
    "hoeffding_d": _st_hoeffding,
    "chatterjee_xi": _st_chatterjee,
    "weighted_pearson": _st_weighted_pearson,
    "sample_gini": lambda a, b: _st_gini(a),
    "winsorized_mean_10": lambda a, b: _st_winsorized_mean(a, 10),
    "winsorized_mean_20": lambda a, b: _st_winsorized_mean(a, 20),
    "median_absolute_deviation_mean": lambda a, b: float(np.median(np.abs(a - a.mean()))),
    "iqr_over_median": lambda a, b: _st_over_median(
        a, lambda v: np.percentile(v, 75) - np.percentile(v, 25)
    ),
    "mad_over_median": lambda a, b: _st_over_median(
        a, lambda v: np.median(np.abs(v - np.median(v)))
    ),
    "robust_coefficient_of_variation": lambda a, b: _st_over_median(
        a, lambda v: np.median(np.abs(v - np.median(v)))
    ),
    "mode": lambda a, b: float(stats.mode(a, keepdims=False).mode),
    "cramers_v": _st_cramers_v,
    "tschuprow_t": _st_tschuprow_t,
    "contingency_coefficient": _st_contingency,
}

for _st_name, _st_ref in _ST_TESTS.items():
    add(
        _st_name,
        "vectors",
        lambda y, p, ref=_st_ref: ref(np.asarray(y, float).ravel(), np.asarray(p, float).ravel()),
    )


# ---------------------------------------------------------------------------
# Probability: calibration, the Brier decomposition and the distribution
# likelihoods
#
# The multiclass fixture has three classes; a binary diagnostic in this family
# reads the last class, which is the convention here.  The reliability and
# resolution terms use equal-width bins on the forecast probability, exactly the
# ten bins a calibration curve is drawn with.  The logistic recalibration pair
# is fitted with an independent optimiser instead of the library's Newton loop.
# ---------------------------------------------------------------------------
_PR_EPS = 1e-12


def _pr_core(y_true, y_pred):
    yt = np.asarray(y_true).ravel()
    P = np.asarray(y_pred, float)
    classes = np.unique(yt)
    idx = np.clip(np.searchsorted(classes, yt), 0, P.shape[1] - 1)
    return yt, P, idx


def _pr_binary(y_true, y_pred):
    _, P, idx = _pr_core(y_true, y_pred)
    y = (idx == P.shape[1] - 1).astype(float)
    return y, np.clip(P[:, -1], _PR_EPS, 1.0 - _PR_EPS)


def _pr_conf_bins(conf, n_bins=10):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    return np.clip(np.digitize(conf, edges[1:-1], right=False), 0, n_bins - 1)


def _pr_reliability(y, p):
    idx = _pr_conf_bins(p)
    total = 0.0
    for b in range(10):
        g = np.where(idx == b)[0]
        if g.size:
            total += g.size / p.size * (p[g].mean() - y[g].mean()) ** 2
    return float(total)


def _pr_resolution(y, p):
    idx = _pr_conf_bins(p)
    base = float(y.mean())
    total = 0.0
    for b in range(10):
        g = np.where(idx == b)[0]
        if g.size:
            total += g.size / p.size * (y[g].mean() - base) ** 2
    return float(total)


def _pr_uncertainty(y):
    base = float(y.mean())
    return float(base * (1.0 - base))


def _pr_logistic_params(y, p):
    logit = np.log(p / (1.0 - p))

    def nll(beta):
        eta = np.clip(beta[0] + beta[1] * logit, -30.0, 30.0)
        return -float(np.sum(y * eta - np.logaddexp(0.0, eta)))

    fit = optimize.minimize(nll, x0=[0.0, 1.0], method="BFGS", tol=1e-14)
    return float(fit.x[0]), float(fit.x[1])


def _pr_onehot(y_true, y_pred):
    yt, P, idx = _pr_core(y_true, y_pred)
    Y = np.zeros_like(P)
    Y[np.arange(idx.size), idx] = 1.0
    return P, Y, idx


def _pr_conditional_entropy(y_true, y_pred, n_bins=10):
    _, P, idx = _pr_core(y_true, y_pred)
    conf = np.clip(P.max(axis=1), _PR_EPS, 1.0 - _PR_EPS)
    correct = (P.argmax(axis=1) == idx).astype(float)
    bins = _pr_conf_bins(conf, n_bins)
    total = 0.0
    for b in range(n_bins):
        g = np.where(bins == b)[0]
        if g.size == 0:
            continue
        rate = float(np.clip(correct[g].mean(), _PR_EPS, 1.0 - _PR_EPS))
        total += g.size / conf.size * (-(rate * np.log(rate) + (1 - rate) * np.log(1 - rate)))
    return float(total)


def _pr_predictive_entropy(y_true, y_pred):
    _, P, _ = _pr_core(y_true, y_pred)
    clip = np.clip(P, _PR_EPS, 1.0)
    return float(np.mean(-np.sum(clip * np.log(clip), axis=1)))


def _pr_hosmer(y_true, y_pred, n_groups=10):
    y, p = _pr_binary(y_true, y_pred)
    order = np.argsort(p, kind="mergesort")
    total = 0.0
    for g in np.array_split(order, min(n_groups, y.size)):
        if g.size == 0:
            continue
        observed = float(y[g].sum())
        expected = float(p[g].sum())
        total += (observed - expected) ** 2 / max(expected * (1.0 - expected / g.size), _PR_EPS)
    return float(total)


def _pr_temperature_nll(y_true, y_pred, temperature):
    _, P, idx = _pr_core(y_true, y_pred)
    logits = np.log(np.clip(P, _PR_EPS, 1.0)) / temperature
    logits = logits - logits.max(axis=1, keepdims=True)
    scaled = np.exp(logits)
    scaled = scaled / scaled.sum(axis=1, keepdims=True)
    picked = np.clip(scaled[np.arange(idx.size), idx], _PR_EPS, 1.0)
    return float(-np.mean(np.log(picked)))


def _pr_interval_arrays(y_true, y_pred):
    y = np.asarray(y_true, float).ravel()
    P = np.asarray(y_pred, float)
    return y, np.minimum(P[:, 0], P[:, 1]), np.maximum(P[:, 0], P[:, 1])


def _pr_unit_scale(y_true, y_pred, family):
    y = np.asarray(y_true, float).ravel()
    mu = np.asarray(y_pred, float)[:, 0]
    z = y - mu
    if family == "normal":
        return float(
            np.mean(z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))
        )
    error = np.abs(z)
    return float(np.mean(error + np.exp(-error) - 0.75))


def _pr_invgauss(y_true, y_pred):
    y = np.asarray(y_true, float).ravel()
    P = np.asarray(y_pred, float)
    mu, lam = np.abs(P[:, 0]), np.abs(P[:, 1])
    return float(-np.mean(stats.invgauss.logpdf(y, mu=mu / lam, scale=lam)))


_PR_CHECKS = {
    "brier_reliability": lambda y, p: _pr_reliability(*_pr_binary(y, p)),
    "brier_resolution": lambda y, p: _pr_resolution(*_pr_binary(y, p)),
    "brier_uncertainty": lambda y, p: _pr_uncertainty(_pr_binary(y, p)[0]),
    "brier_skill_score": lambda y, p: (
        1.0
        - np.mean((_pr_binary(y, p)[1] - _pr_binary(y, p)[0]) ** 2)
        / np.mean((_pr_binary(y, p)[0] - np.mean(_pr_binary(y, p)[0])) ** 2)
    ),
    "calibration_ratio": lambda y, p: float(
        _pr_binary(y, p)[1].mean() / _pr_binary(y, p)[0].mean()
    ),
    "calibration_slope": lambda y, p: _pr_logistic_params(*_pr_binary(y, p))[1],
    "calibration_intercept": lambda y, p: _pr_logistic_params(*_pr_binary(y, p))[0],
    "class_wise_log_loss_1": lambda y, p: _pr_classwise_log_loss(y, p, 1),
    "class_wise_log_loss_2": lambda y, p: _pr_classwise_log_loss(y, p, 2),
    "conditional_entropy": lambda y, p: _pr_conditional_entropy(y, p),
    "discrimination_slope": lambda y, p: float(
        _pr_binary(y, p)[1][_pr_binary(y, p)[0] == 1].mean()
        - _pr_binary(y, p)[1][_pr_binary(y, p)[0] == 0].mean()
    ),
    "log_score": lambda y, p: float(
        np.mean(
            np.log(
                np.clip(
                    _pr_core(y, p)[1][np.arange(_pr_core(y, p)[0].size), _pr_core(y, p)[2]],
                    _PR_EPS,
                    1.0,
                )
            )
        )
    ),
    "hosmer_lemeshow_statistic": _pr_hosmer,
    "ks_calibration": lambda y, p: _pr_ks(y, p),
    "margin": lambda y, p: float(
        np.mean(
            np.sort(np.asarray(p, float), axis=1)[:, -1]
            - np.sort(np.asarray(p, float), axis=1)[:, -2]
        )
    ),
    "mutual_information_prediction": lambda y, p: (
        _pr_predictive_entropy(y, p) - _pr_conditional_entropy(y, p)
    ),
    "ranked_probability_score": lambda y, p: _pr_rps(y, p),
    "resolution_skill_score": lambda y, p: (
        _pr_resolution(*_pr_binary(y, p)) / _pr_uncertainty(_pr_binary(y, p)[0])
    ),
    "uncertainty_skill_score": lambda y, p: (
        1.0 - _pr_reliability(*_pr_binary(y, p)) / _pr_uncertainty(_pr_binary(y, p)[0])
    ),
    "spiegelhalter_z": lambda y, p: _pr_spiegelhalter(y, p),
    "zero_one_score": lambda y, p: float(
        (_pr_core(y, p)[1].argmax(axis=1) == _pr_core(y, p)[2]).mean()
    ),
    "temperature_nll_0_5": lambda y, p: _pr_temperature_nll(y, p, 0.5),
    "temperature_nll_1_5": lambda y, p: _pr_temperature_nll(y, p, 1.5),
    "temperature_nll_2": lambda y, p: _pr_temperature_nll(y, p, 2.0),
}


def _pr_classwise_log_loss(y_true, y_pred, label):
    _, P, idx = _pr_core(y_true, y_pred)
    hit = (idx == label).astype(float)
    return float(
        -np.mean(
            hit * np.log(np.clip(P[:, label], _PR_EPS, 1.0))
            + (1 - hit) * np.log(np.clip(1.0 - P[:, label], _PR_EPS, 1.0))
        )
    )


def _pr_ks(y_true, y_pred):
    y, p = _pr_binary(y_true, y_pred)
    order = np.argsort(p, kind="mergesort")
    y, p = y[order], p[order]
    return float(np.max(np.abs(np.cumsum(y) / y.size - np.cumsum(p) / p.size)))


def _pr_rps(y_true, y_pred):
    P, Y, _ = _pr_onehot(y_true, y_pred)
    if P.shape[1] == 2:
        return float(np.mean((P[:, 1] - Y[:, 1]) ** 2))
    return float(
        np.mean(
            np.sum((np.cumsum(P, axis=1)[:, :-1] - np.cumsum(Y, axis=1)[:, :-1]) ** 2, axis=1)
            / (P.shape[1] - 1)
        )
    )


def _pr_spiegelhalter(y_true, y_pred):
    y, p = _pr_binary(y_true, y_pred)
    denom = float(np.sqrt(np.sum(p * (1.0 - p))))
    return float(abs(y.sum() - p.sum()) / denom) if denom > 0 else 0.0


for _pr_name, _pr_ref in _PR_CHECKS.items():
    add(_pr_name, "proba", _pr_ref)

add(
    "coverage_90",
    "intervals",
    lambda y, p: float(
        np.mean(
            (np.asarray(y, float).ravel() >= _pr_interval_arrays(y, p)[1])
            & (np.asarray(y, float).ravel() <= _pr_interval_arrays(y, p)[2])
        )
    ),
)
add(
    "interval_width_90",
    "intervals",
    lambda y, p: float(np.mean(np.abs(np.asarray(p, float)[:, 1] - np.asarray(p, float)[:, 0]))),
)
add(
    "interval_score_90",
    "intervals",
    lambda y, p: (
        lambda yr, lo, hi: float(
            np.mean((hi - lo) + 20.0 * np.maximum(0.0, lo - yr) + 20.0 * np.maximum(0.0, yr - hi))
        )
    )(*_pr_interval_arrays(y, p)),
)
add(
    "nll_uniform",
    "intervals",
    lambda y, p: (
        lambda yr, lo, hi: float(
            np.mean(
                np.log(np.maximum(hi - lo, _PR_EPS))
                + 100.0 * np.maximum(0.0, np.maximum(lo - yr, yr - hi))
            )
        )
    )(*_pr_interval_arrays(y, p)),
)
add("crps_normal_unit_scale", "distribution_real", lambda y, p: _pr_unit_scale(y, p, "normal"))
add("crps_laplace_unit_scale", "distribution_real", lambda y, p: _pr_unit_scale(y, p, "laplace"))
add(
    "nll_chi_square_3",
    "distribution_positive",
    lambda y, p: float(-np.mean(stats.chi2(df=3).logpdf(np.asarray(y, float).ravel()))),
)
add("nll_inverse_gaussian", "distribution_positive", _pr_invgauss)


# ---------------------------------------------------------------------------
# Distance: the numeric and informational metrics
#
# Histogram-based distances normalise |x| to a probability vector first, which
# is what makes them comparable across scales.  Every log is base 2 unless the
# name carries a nats suffix, matching the rest of the catalog.
# ---------------------------------------------------------------------------
_DS_EPS = 1e-12


def _ds_hist(y_true, y_pred):
    a = np.abs(np.asarray(y_true, float).ravel())
    b = np.abs(np.asarray(y_pred, float).ravel())
    return a / a.sum(), b / b.sum()


def _ds_mutual_information(a, b):
    ua = {v: i for i, v in enumerate(np.unique(a))}
    ub = {v: i for i, v in enumerate(np.unique(b))}
    tab = np.zeros((len(ua), len(ub)))
    for x, y in zip(a, b):
        tab[ua[x], ub[y]] += 1
    joint = tab / tab.sum()
    px, py = joint.sum(axis=1), joint.sum(axis=0)
    total = 0.0
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            if joint[i, j] > 0:
                total += joint[i, j] * math.log(joint[i, j] / (px[i] * py[j]))
    return total


def _ds_kendall_discordant(y_true, y_pred):
    a = np.asarray(y_true, float).ravel()
    b = np.asarray(y_pred, float).ravel()
    conc = disc = 0.0
    for i in range(a.size - 1):
        da = a[i + 1 :] - a[i]
        db = b[i + 1 :] - b[i]
        conc += float(np.sum((da * db) > 0))
        disc += float(np.sum((da * db) < 0))
    return disc / (conc + disc)


def _ds_unit_hist(y_true, y_pred):
    p, q = _ds_hist(y_true, y_pred)
    return {
        "bhattacharyya": float(-np.log(np.maximum(np.sum(np.sqrt(p * q)), _DS_EPS))),
        "fidelity": float(np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(p * q))))),
        "matusita": float(np.sqrt(max(1.0 - np.sum(np.sqrt(p * q)), 0.0))),
        "hassanat": float(1.0 - np.sum(np.minimum(p, q)) / np.sum(np.maximum(p, q))),
        "renyi2": float(np.log2(1.0 + np.sum((p - q) ** 2 / np.maximum(p + q, _DS_EPS)))),
    }


_DS_CHECKS = {
    "bhattacharyya_distance": lambda y, p: _ds_unit_hist(y, p)["bhattacharyya"],
    "fidelity_distance": lambda y, p: _ds_unit_hist(y, p)["fidelity"],
    "matusita_distance": lambda y, p: _ds_unit_hist(y, p)["matusita"],
    "hassanat_distance": lambda y, p: _ds_unit_hist(y, p)["hassanat"],
    "renyi2_distance": lambda y, p: _ds_unit_hist(y, p)["renyi2"],
    "kl_symmetric_distance": lambda y, p: (
        lambda pp, qq: float(
            np.sum(pp * np.log2(np.maximum(pp, _DS_EPS) / np.maximum(qq, _DS_EPS)))
            + np.sum(qq * np.log2(np.maximum(qq, _DS_EPS) / np.maximum(pp, _DS_EPS)))
        )
    )(*_ds_hist(y, p)),
    "clark_distance": lambda y, p: float(
        np.sqrt(
            np.sum(
                (
                    (np.asarray(y, float).ravel() - np.asarray(p, float).ravel())
                    / np.maximum(
                        np.abs(np.asarray(y, float).ravel()) + np.abs(np.asarray(p, float).ravel()),
                        _DS_EPS,
                    )
                )
                ** 2
            )
        )
    ),
    "motyka_distance": lambda y, p: float(
        1.0
        - np.sum(
            np.minimum(np.abs(np.asarray(y, float).ravel()), np.abs(np.asarray(p, float).ravel()))
        )
        / np.sum(np.abs(np.asarray(y, float).ravel()) + np.abs(np.asarray(p, float).ravel()))
    ),
    "kendall_distance": _ds_kendall_discordant,
    "spearman_distance": lambda y, p: float(
        1.0
        - np.corrcoef(stats.rankdata(np.asarray(y, float)), stats.rankdata(np.asarray(p, float)))[
            0, 1
        ]
    ),
    "standardized_euclidean_distance": lambda y, p: (
        lambda a, b: float(np.sqrt(np.sum(((a - b) / np.std(np.concatenate([a, b]))) ** 2)))
    )(np.asarray(y, float).ravel(), np.asarray(p, float).ravel()),
    "max_mean_discrepancy": lambda y, p: (
        lambda a, b: float(abs(a.mean() - b.mean()) / np.std(np.concatenate([a, b])))
    )(np.asarray(y, float).ravel(), np.asarray(p, float).ravel()),
    "energy_distance": lambda y, p: (
        lambda a, b: float(
            np.sqrt(
                max(
                    2.0 * np.mean(np.abs(a[:, None] - b[None, :]))
                    - np.mean(np.abs(a[:, None] - a[None, :]))
                    - np.mean(np.abs(b[:, None] - b[None, :])),
                    0.0,
                )
            )
        )
    )(np.asarray(y, float).ravel(), np.asarray(p, float).ravel()),
    "mutual_information_distance": lambda y, p: (
        lambda a, b: float(
            1.0
            - _ds_mutual_information(a, b)
            / max(
                stats.entropy(np.unique(a, return_counts=True)[1]),
                stats.entropy(np.unique(b, return_counts=True)[1]),
            )
        )
    )(np.asarray(y).ravel(), np.asarray(p).ravel()),
}

for _ds_name, _ds_ref in _DS_CHECKS.items():
    add(_ds_name, "vectors", _ds_ref)


# ---------------------------------------------------------------------------
# Clustering: internal geometry, pair-counting indices and label agreement
#
# The feature fixture carries three clusters in three dimensions, so every
# internal index is recomputed from the point matrix: centroids, the within and
# between sums of squares, the full pairwise distance matrix, and the radii as
# the mean distance of the members to their centroid.  The external indices
# count pairs straight from the contingency table; the pair precision, recall
# and F1 use the labelling produced by greedy majority matching.  All Shannon
# terms are base two, and every spread is a sample standard deviation.
# ---------------------------------------------------------------------------
_CL_EPS = 1e-12


def _cl_pairwise(M):
    return np.sqrt(((M[:, None, :] - M[None, :, :]) ** 2).sum(axis=2))


def _cl_centroids(M, lab):
    u = np.unique(lab)
    return np.array([M[lab == c].mean(axis=0) for c in u]), u


def _cl_within(M, lab):
    C, u = _cl_centroids(M, lab)
    return float(sum(((M[lab == c] - C[i]) ** 2).sum() for i, c in enumerate(u)))


def _cl_between(M, lab):
    C, u = _cl_centroids(M, lab)
    g = M.mean(axis=0)
    return float(sum((lab == c).sum() * ((C[i] - g) ** 2).sum() for i, c in enumerate(u)))


def _cl_pairs(M, lab, same):
    D = _cl_pairwise(M)
    n = M.shape[0]
    vals = [D[i, j] for i in range(n) for j in range(i + 1, n) if (lab[i] == lab[j]) == same]
    return np.array(vals) if vals else np.array([0.0])


def _cl_radii(M, lab):
    C, u = _cl_centroids(M, lab)
    return np.array(
        [np.mean(np.sqrt(((M[lab == c] - C[i]) ** 2).sum(axis=1))) for i, c in enumerate(u)]
    )


def _cl_contingency(a, b):
    ua, ub = np.unique(a), np.unique(b)
    table = np.zeros((ua.size, ub.size))
    for x, y in zip(a, b):
        table[np.searchsorted(ua, x), np.searchsorted(ub, y)] += 1
    return table


def _cl_ent(v):
    _, counts = np.unique(v, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def _cl_joint_ent(a, b):
    table = _cl_contingency(a, b)
    p = table / table.sum()
    q = p[p > 0]
    return float(-(q * np.log2(q)).sum())


def _cl_mi(a, b):
    return _cl_ent(a) + _cl_ent(b) - _cl_joint_ent(a, b)


def _cl_comb2(n):
    return n * (n - 1) / 2.0


def _cl_silhouette(M, lab):
    D = _cl_pairwise(M)
    u = np.unique(lab)
    scores = []
    for i in range(M.shape[0]):
        own = lab == lab[i]
        if own.sum() <= 1:
            continue
        a = D[i, own].sum() / (own.sum() - 1)
        b = min(D[i, lab == c].mean() for c in u if c != lab[i])
        scores.append((b - a) / max(a, b))
    return np.array(scores)


def _cl_davies_bouldin(M, lab, metric):
    C, u = _cl_centroids(M, lab)
    k = u.size
    if metric == "manhattan":
        dist = np.sum(np.abs(C[:, None, :] - C[None, :, :]), axis=2)
    elif metric == "cosine":
        norms = np.linalg.norm(C, axis=1)
        norms[norms == 0] = 1.0
        dist = 1.0 - (C @ C.T) / np.outer(norms, norms)
    else:
        dist = np.sqrt(((C[:, None, :] - C[None, :, :]) ** 2).sum(axis=2))
    if metric == "manhattan":
        spread = np.array(
            [np.mean(np.abs(M[lab == c] - C[i]).sum(axis=1)) for i, c in enumerate(u)]
        )
    else:
        spread = _cl_radii(M, lab)
    per_cluster = []
    for i in range(k):
        options = [
            (spread[i] + spread[j]) / dist[i, j] for j in range(k) if j != i and dist[i, j] > 0
        ]
        per_cluster.append(max(options) if options else 0.0)
    return float(np.mean(per_cluster))


def _cl_greedy(M_lab_true, M_lab_pred):
    table = _cl_contingency(M_lab_pred, M_lab_true)
    true_labels = np.unique(M_lab_true)
    pred_labels = np.unique(M_lab_pred)
    mapped = true_labels[np.argmax(table, axis=1)]
    return mapped[np.searchsorted(pred_labels, M_lab_pred)]


def _cl_pair_prf(a, b):
    predicted = _cl_greedy(a, b)
    tp = fp = fn = 0.0
    for i in range(a.size - 1):
        same_true = a[i + 1 :] == a[i]
        same_pred = predicted[i + 1 :] == predicted[i]
        tp += float(np.sum(same_true & same_pred))
        fp += float(np.sum(~same_true & same_pred))
        fn += float(np.sum(same_true & ~same_pred))
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return precision, recall, 2.0 * precision * recall / (precision + recall)


def _cl_feature_refs(X, L):
    D = _cl_pairwise(X)
    C, U = _cl_centroids(X, L)
    R = _cl_radii(X, L)
    W = _cl_within(X, L)
    B = _cl_between(X, L)
    intra = _cl_pairs(X, L, True)
    inter = _cl_pairs(X, L, False)
    cent = np.sqrt(((C[:, None, :] - C[None, :, :]) ** 2).sum(axis=2))
    off = cent[np.triu_indices(U.size, 1)]
    norms = np.linalg.norm(C, axis=1)
    sil = _cl_silhouette(X, L)
    all_pairs = D[np.triu_indices(X.shape[0], 1)]
    low = float(np.sort(all_pairs)[: intra.size].sum())
    high = float(np.sort(all_pairs)[-intra.size :].sum())
    spread = float(np.mean(np.sqrt(((X - X.mean(axis=0)) ** 2).sum(axis=1))))
    nearest = np.array([np.delete(cent[i], i).min() for i in range(U.size)])
    positive = cent[cent > 0]
    sizes = np.array([(L == c).sum() for c in U], float)
    return {
        "aic_score": lambda: X.shape[0] * math.log(max(W / X.shape[0], _CL_EPS)) + 2 * U.size,
        "bic_score": lambda: (
            X.shape[0] * math.log(max(W / X.shape[0], _CL_EPS)) + U.size * math.log(X.shape[0])
        ),
        "ball_hall_index": lambda: W / U.size,
        "between_cluster_ss": lambda: B,
        "within_distance_max": lambda: float(intra.max()),
        "within_distance_mean": lambda: float(intra.mean()),
        "within_distance_median": lambda: float(np.median(intra)),
        "between_distance_max": lambda: float(inter.max()),
        "between_distance_mean": lambda: float(inter.mean()),
        "between_distance_min": lambda: float(inter.min()),
        "c_index": lambda: float((intra.sum() - low) / (high - low)),
        "davies_bouldin_cosine": lambda: _cl_davies_bouldin(X, L, "cosine"),
        "davies_bouldin_manhattan": lambda: _cl_davies_bouldin(X, L, "manhattan"),
        "silhouette_max": lambda: float(sil.max()),
        "silhouette_median": lambda: float(np.median(sil)),
        "silhouette_min": lambda: float(sil.min()),
        "dunn_index": lambda: float(inter.min() / intra.max()),
        "cluster_cohesion": lambda: float(1.0 - W / (W + B)),
        "cluster_compactness": lambda: float(intra.mean() / spread),
        "intra_inter_ratio": lambda: float(intra.mean() / inter.mean()),
        "mean_centroid_distance": lambda: float(off.mean()),
        "min_centroid_distance": lambda: float(off.min()),
        "max_centroid_distance": lambda: float(off.max()),
        "centroid_distance_std": lambda: float(off.std(ddof=1)),
        "centroid_norm_std": lambda: float(norms.std(ddof=1)),
        "mean_nearest_cluster_distance": lambda: float(nearest.mean()),
        "min_nearest_cluster_distance": lambda: float(nearest.min()),
        "cluster_density": lambda: float(X.shape[0] / (U.size * max(R.mean() ** 2, _CL_EPS))),
        "cluster_separation_ratio": lambda: float(inter.mean() / intra.mean()),
        "radius_std": lambda: float(R.std(ddof=1)),
        "gap_statistic": lambda: float(B / (B + W) * math.log(U.size)),
        "explained_variance": lambda: float(B / (B + W)),
        "hartigan_index": lambda: float(math.log(B / W)),
        "trace_w": lambda: float(W),
        "trace_b": lambda: float(B),
        "separation_index": lambda: float(off.min() / R.max()),
        "xie_beni_index": lambda: float(W / (X.shape[0] * positive.min() ** 2)),
        "singleton_fraction": lambda: float(np.mean(sizes == 1)),
        "n_non_singleton_clusters": lambda: float((sizes > 1).sum()),
        "point_centroid_distance_mean": lambda: float(R.mean()),
        "point_centroid_distance_max": lambda: float(R.max()),
    }


def _cl_cluster_refs(A, B):
    table = _cl_contingency(A, B)
    n = A.size
    tp = float(sum(_cl_comb2(v) for v in table.ravel()))
    same_a = float(sum(_cl_comb2(v) for v in table.sum(axis=1)))
    same_b = float(sum(_cl_comb2(v) for v in table.sum(axis=0)))
    precision, recall, f1 = _cl_pair_prf(A, B)
    expected = np.outer(table.sum(1), table.sum(0)) / n
    chi2 = float(((table - expected) ** 2 / np.maximum(expected, _CL_EPS)).sum())
    approx = (np.unique(A).size - 1) * (np.unique(B).size - 1) / (2.0 * n * math.log(2.0))
    base = n - table.sum(axis=1).max()
    error = 0.0
    for j in range(table.shape[1]):
        column = table[:, j]
        error += column.sum() - column.max()
    return {
        "cluster_jaccard_pairs": lambda: float(tp / (tp + same_b - tp + same_a - tp)),
        "cluster_dice_pairs": lambda: float(2.0 * tp / (2.0 * tp + same_b - tp + same_a - tp)),
        "purity_score": lambda: float(table.max(axis=1).sum() / n),
        "cluster_accuracy_greedy": lambda: float(np.mean(_cl_greedy(A, B) == A)),
        "cluster_precision_greedy": lambda: float(precision),
        "cluster_recall_greedy": lambda: float(recall),
        "cluster_f1_greedy": lambda: float(f1),
        "cluster_entropy_conditional": lambda: float(_cl_joint_ent(A, B) - _cl_ent(B)),
        "cluster_nmi": lambda: float(_cl_mi(A, B) / max(_cl_ent(A), _cl_ent(B))),
        "cluster_lambda": lambda: float((base - error) / base),
        "cluster_contingency_chi2": lambda: chi2,
        "cluster_cramers_v": lambda: float(math.sqrt(chi2 / (n * max(min(table.shape) - 1, 1)))),
        "adjusted_mutual_information_clusters": lambda: float(
            (_cl_mi(A, B) - approx) / (max(_cl_ent(A), _cl_ent(B)) - approx)
        ),
    }


_CL_FEATURE_NAMES = (
    "aic_score",
    "bic_score",
    "ball_hall_index",
    "between_cluster_ss",
    "within_distance_max",
    "within_distance_mean",
    "within_distance_median",
    "between_distance_max",
    "between_distance_mean",
    "between_distance_min",
    "c_index",
    "davies_bouldin_cosine",
    "davies_bouldin_manhattan",
    "silhouette_max",
    "silhouette_median",
    "silhouette_min",
    "dunn_index",
    "cluster_cohesion",
    "cluster_compactness",
    "intra_inter_ratio",
    "mean_centroid_distance",
    "min_centroid_distance",
    "max_centroid_distance",
    "centroid_distance_std",
    "centroid_norm_std",
    "mean_nearest_cluster_distance",
    "min_nearest_cluster_distance",
    "cluster_density",
    "cluster_separation_ratio",
    "radius_std",
    "gap_statistic",
    "explained_variance",
    "hartigan_index",
    "trace_w",
    "trace_b",
    "separation_index",
    "xie_beni_index",
    "singleton_fraction",
    "n_non_singleton_clusters",
    "point_centroid_distance_mean",
    "point_centroid_distance_max",
)

_CL_CLUSTER_NAMES = (
    "cluster_jaccard_pairs",
    "cluster_dice_pairs",
    "purity_score",
    "cluster_accuracy_greedy",
    "cluster_precision_greedy",
    "cluster_recall_greedy",
    "cluster_f1_greedy",
    "cluster_entropy_conditional",
    "cluster_nmi",
    "cluster_lambda",
    "cluster_contingency_chi2",
    "cluster_cramers_v",
    "adjusted_mutual_information_clusters",
)

for _cl_name in _CL_FEATURE_NAMES:
    add(
        _cl_name,
        "features_labels",
        lambda y, p, _n=_cl_name: _cl_feature_refs(np.asarray(y, float), np.asarray(p).ravel())[
            _n
        ](),
    )

for _cl_name in _CL_CLUSTER_NAMES:
    add(
        _cl_name,
        "clusters",
        lambda y, p, _n=_cl_name: _cl_cluster_refs(np.asarray(y).ravel(), np.asarray(p).ravel())[
            _n
        ](),
    )


# ---------------------------------------------------------------------------
# Time series: accuracy, direction, residual structure and forecast intervals
#
# The series fixture is a random walk with a noisy forecast, so the error series
# has structure and the interval metrics are not degenerate.  The residual
# autocorrelation is the mean-centred Pearson correlation of the two lagged
# halves; the partial autocorrelation at lag two is the last coefficient of an
# AR(2) regression with a constant, which is what makes it location invariant.
# The spectral terms use the periodogram of the demeaned residuals, the Hurst
# exponent the rescaled range over scales 4, 8, 16 and 32, and the interval
# scores a normal band around the forecast with the sample standard deviation of
# the errors.
# ---------------------------------------------------------------------------
_TS_EPS = 1e-12


def _tsr_series(y, p):
    a = np.asarray(y, float).ravel()
    b = np.asarray(p, float).ravel()
    return a, b, b - a


def _tsr_acf(v, lag):
    x = v[:-lag] - v[:-lag].mean()
    y = v[lag:] - v[lag:].mean()
    return float(np.sum(x * y) / math.sqrt(np.sum(x * x) * np.sum(y * y)))


def _tsr_ols(x, y):
    xm, ym = x.mean(), y.mean()
    slope = float(np.sum((x - xm) * (y - ym)) / np.sum((x - xm) ** 2))
    return slope, float(ym - slope * xm)


def _tsr_sigma(a, b):
    return float(np.std(b - a, ddof=1))


def _tsr_band(a, b, alpha=0.1):
    half = stats.norm.ppf(1.0 - alpha / 2.0) * _tsr_sigma(a, b)
    return b - half, b + half


def _tsr_pinball(a, b, q):
    forecast = b + stats.norm.ppf(q) * _tsr_sigma(a, b)
    error = a - forecast
    return float(np.mean(np.maximum(q * error, (q - 1.0) * error)))


def _tsr_spectrum(e):
    return np.abs(np.fft.rfft(e - e.mean())) ** 2


def _tsr_entropy(values):
    _, counts = np.unique(values, return_counts=True)
    q = counts / counts.sum()
    return float(-np.sum(q * np.log2(q)))


def _tsr_lz(values):
    text = "".join(str(int(v)) for v in (values > np.median(values)).astype(int))
    i, length, runs = 0, 1, 1
    while True:
        if i + length > len(text):
            runs += 1
            break
        if text[i : i + length] in text[:i]:
            length += 1
        else:
            runs += 1
            i += length
            length = 1
        if i >= len(text):
            break
    n = len(text)
    return runs * math.log2(max(n, 2)) / max(n, 1)


def _tsr_dtw(a, b):
    cost = np.full((a.size + 1, b.size + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, a.size + 1):
        for j in range(1, b.size + 1):
            cost[i, j] = abs(a[i - 1] - b[j - 1]) + min(
                cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1]
            )
    return float(cost[a.size, b.size])


def _tsr_hurst(values):
    pairs = []
    for scale in (4, 8, 16, 32):
        chunks = [values[i : i + scale] for i in range(0, values.size - scale + 1, scale)]
        ratios = []
        for chunk in chunks:
            deviation = np.cumsum(chunk - chunk.mean())
            spread = deviation.max() - deviation.min()
            if chunk.std() > 0:
                ratios.append(spread / chunk.std())
        if ratios:
            pairs.append((math.log(scale), math.log(float(np.mean(ratios)))))
    x = np.array([pair[0] for pair in pairs])
    y = np.array([pair[1] for pair in pairs])
    return float(np.polyfit(x, y, 1)[0])


def _tsr_runs(e):
    signs = (e > 0).astype(int)
    runs = 1 + int(np.sum(np.diff(signs) != 0))
    n1 = int(signs.sum())
    n0 = signs.size - n1
    expected = 1.0 + 2.0 * n1 * n0 / signs.size
    variance = 2.0 * n1 * n0 * (2.0 * n1 * n0 - signs.size) / (signs.size**2 * (signs.size - 1.0))
    return float((runs - expected) / math.sqrt(max(variance, _TS_EPS)))


def _tsr_pacf2(e):
    size = e.size - 2
    design = np.column_stack([np.ones(size), e[1:-1], e[:-2]])
    return float(np.linalg.solve(design.T @ design, design.T @ e[2:])[2])


def _tsr_seasonal(a):
    period = max(2, a.size // 5)
    return np.array([a[i::period].mean() for i in range(period)]), period


def _tsr_interval_mean(a, b):
    lower, upper = _tsr_band(a, b)
    return float(
        np.mean(
            (upper - lower)
            + 20.0 * np.where(a < lower, lower - a, 0.0)
            + 20.0 * np.where(a > upper, a - upper, 0.0)
        )
    )


def _tsr_trend(a):
    slope, intercept = _tsr_ols(np.arange(a.size), a)
    return a - (intercept + slope * np.arange(a.size))


def _tsr_probabilities(a, b):
    labels = (a > np.median(a)).astype(float)
    logits = (b - np.median(b)) / max(np.std(b), _TS_EPS)
    return labels, 1.0 / (1.0 + np.exp(-logits))


_TS_CHECKS = {
    "ts_acf_first_negative": lambda y, p: float(
        next(
            (
                lag
                for lag in range(1, min(30, np.asarray(y).size))
                if _tsr_acf(_tsr_series(y, p)[2], lag) < 0
            ),
            0,
        )
    ),
    "ts_actual_volatility_ratio": lambda y, p: (lambda a, b, e: float(np.std(a) / np.std(b)))(
        *_tsr_series(y, p)
    ),
    "ts_autocorrelation_lag5": lambda y, p: _tsr_acf(_tsr_series(y, p)[2], 5),
    "ts_autocorrelation_peak": lambda y, p: float(
        max(_tsr_acf(_tsr_series(y, p)[2], lag) for lag in range(1, min(11, np.asarray(y).size)))
    ),
    "ts_brier_forecast": lambda y, p: (
        lambda a, b, e: float(
            np.mean((_tsr_probabilities(a, b)[1] - _tsr_probabilities(a, b)[0]) ** 2)
        )
    )(*_tsr_series(y, p)),
    "ts_calibration_error": lambda y, p: (
        lambda a, b, e: float(
            abs(np.mean((a >= _tsr_band(a, b)[0]) & (a <= _tsr_band(a, b)[1])) - 0.9)
        )
    )(*_tsr_series(y, p)),
    "ts_complexity_ratio": lambda y, p: (
        lambda a, b, e: float(_tsr_lz(b) / max(_tsr_lz(a), _TS_EPS))
    )(*_tsr_series(y, p)),
    "ts_cosine_similarity": lambda y, p: (
        lambda a, b, e: float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))
    )(*_tsr_series(y, p)),
    "ts_coverage_90": lambda y, p: (
        lambda a, b, e: float(np.mean((a >= _tsr_band(a, b)[0]) & (a <= _tsr_band(a, b)[1])))
    )(*_tsr_series(y, p)),
    "ts_crps_normal_approx": lambda y, p: (
        lambda a, b, e: float(
            np.mean(
                (
                    lambda sigma, z: (
                        sigma
                        * (
                            z * (2.0 * stats.norm.cdf(z) - 1.0)
                            + 2.0 * stats.norm.pdf(z)
                            - 1.0 / math.sqrt(math.pi)
                        )
                    )
                )(_tsr_sigma(a, b), (a - b) / _tsr_sigma(a, b))
            )
        )
    )(*_tsr_series(y, p)),
    "ts_detrended_fluctuation": lambda y, p: (
        lambda a, b, e: float(np.sqrt(np.mean(_tsr_trend(a) ** 2)))
    )(*_tsr_series(y, p)),
    "ts_directional_accuracy": lambda y, p: (
        lambda a, b, e: float(np.mean(np.sign(np.diff(a)) == np.sign(np.diff(b))))
    )(*_tsr_series(y, p)),
    "ts_directional_accuracy_weighted": lambda y, p: (
        lambda a, b, e: float(
            np.sum((np.sign(np.diff(a)) == np.sign(np.diff(b))) * np.abs(np.diff(a)))
            / np.sum(np.abs(np.diff(a)))
        )
    )(*_tsr_series(y, p)),
    "ts_dominant_frequency": lambda y, p: float(
        np.argmax(_tsr_spectrum(_tsr_series(y, p)[2])[1:]) + 1
    ),
    "ts_dtw_distance": lambda y, p: (lambda a, b, e: _tsr_dtw(a, b))(*_tsr_series(y, p)),
    "ts_error_autocorrelation": lambda y, p: _tsr_acf(_tsr_series(y, p)[2], 1),
    "ts_error_entropy": lambda y, p: _tsr_entropy(np.sign(_tsr_series(y, p)[2])),
    "ts_explained_variance_forecast": lambda y, p: (
        lambda a, b, e: float(1.0 - np.var(b - a) / np.var(a))
    )(*_tsr_series(y, p)),
    "ts_forecast_bias_probability": lambda y, p: (lambda a, b, e: float(np.mean(e > 0)))(
        *_tsr_series(y, p)
    ),
    "ts_forecast_bias_ratio": lambda y, p: (lambda a, b, e: float(np.sum(b) / np.sum(a)))(
        *_tsr_series(y, p)
    ),
    "ts_forecast_smoothness": lambda y, p: (
        lambda a, b, e: float(np.mean(np.abs(np.diff(b, n=2))) / np.mean(np.abs(np.diff(a, n=2))))
    )(*_tsr_series(y, p)),
    "ts_forecast_volatility_ratio": lambda y, p: (
        lambda a, b, e: float(np.std(np.diff(b)) / np.std(np.diff(a)))
    )(*_tsr_series(y, p)),
    "ts_hit_rate": lambda y, p: (lambda a, b, e: float(np.mean(np.abs(e) <= np.median(np.abs(a)))))(
        *_tsr_series(y, p)
    ),
    "ts_hurst_exponent": lambda y, p: _tsr_hurst(_tsr_series(y, p)[0]),
    "ts_intercept": lambda y, p: _tsr_ols(np.arange(np.asarray(y).size), _tsr_series(y, p)[0])[1],
    "ts_interval_score_90": lambda y, p: _tsr_interval_mean(*_tsr_series(y, p)[:2]),
    "ts_ljung_box_lag10": lambda y, p: (
        lambda e: float(
            e.size * (e.size + 2.0) * sum(_tsr_acf(e, k) ** 2 / (e.size - k) for k in range(1, 11))
        )
    )(_tsr_series(y, p)[2]),
    "ts_ljung_box_lag5": lambda y, p: (
        lambda e: float(
            e.size * (e.size + 2.0) * sum(_tsr_acf(e, k) ** 2 / (e.size - k) for k in range(1, 6))
        )
    )(_tsr_series(y, p)[2]),
    "ts_log_score_forecast": lambda y, p: (
        lambda a, b, e: (
            -float(
                np.mean(
                    (
                        lambda labels, prob: (
                            labels * np.log(prob) + (1.0 - labels) * np.log(1.0 - prob)
                        )
                    )(
                        _tsr_probabilities(a, b)[0],
                        np.clip(_tsr_probabilities(a, b)[1], _TS_EPS, 1.0 - _TS_EPS),
                    )
                )
            )
        )
    )(*_tsr_series(y, p)),
    "ts_mae_relative": lambda y, p: (
        lambda a, b, e: float(np.mean(np.abs(e)) / np.mean(np.abs(a)))
    )(*_tsr_series(y, p)),
    "ts_no_change_accuracy": lambda y, p: (
        lambda a, b, e: float(
            np.mean((np.abs(np.diff(a)) <= _TS_EPS) == (np.abs(b[1:] - a[:-1]) <= _TS_EPS))
        )
    )(*_tsr_series(y, p)),
    "ts_nrmse_iqr": lambda y, p: (
        lambda a, b, e: float(
            np.sqrt(np.mean(e**2)) / (np.percentile(a, 75) - np.percentile(a, 25))
        )
    )(*_tsr_series(y, p)),
    "ts_nrmse_range": lambda y, p: (lambda a, b, e: float(np.sqrt(np.mean(e**2)) / np.ptp(a)))(
        *_tsr_series(y, p)
    ),
    "ts_nrmse_std": lambda y, p: (lambda a, b, e: float(np.sqrt(np.mean(e**2)) / np.std(a)))(
        *_tsr_series(y, p)
    ),
    "ts_partial_autocorrelation_lag1": lambda y, p: _tsr_acf(_tsr_series(y, p)[2], 1),
    "ts_partial_autocorrelation_lag2": lambda y, p: _tsr_pacf2(_tsr_series(y, p)[2]),
    "ts_peak_distance": lambda y, p: (
        lambda a, b, e: float(abs(int(np.argmax(a)) - int(np.argmax(b))))
    )(*_tsr_series(y, p)),
    "ts_peak_magnitude_error": lambda y, p: (lambda a, b, e: float(abs(np.max(a) - np.max(b))))(
        *_tsr_series(y, p)
    ),
    "ts_peak_timing_error": lambda y, p: (
        lambda a, b, e: float(abs(int(np.argmax(a)) - int(np.argmax(b))))
    )(*_tsr_series(y, p)),
    "ts_pinball_loss_q10": lambda y, p: (lambda a, b, e: _tsr_pinball(a, b, 0.1))(
        *_tsr_series(y, p)
    ),
    "ts_pinball_loss_q90": lambda y, p: (lambda a, b, e: _tsr_pinball(a, b, 0.9))(
        *_tsr_series(y, p)
    ),
    "ts_pocid": lambda y, p: (
        lambda a, b, e: float(np.mean(np.sign(np.diff(a)) == np.sign(b[1:] - a[:-1])))
    )(*_tsr_series(y, p)),
    "ts_prediction_interval_width": lambda y, p: (
        lambda a, b, e: float(2.0 * stats.norm.ppf(0.975) * _tsr_sigma(a, b))
    )(*_tsr_series(y, p)),
    "ts_quantile_loss_05": lambda y, p: (lambda a, b, e: _tsr_pinball(a, b, 0.05))(
        *_tsr_series(y, p)
    ),
    "ts_quantile_loss_95": lambda y, p: (lambda a, b, e: _tsr_pinball(a, b, 0.95))(
        *_tsr_series(y, p)
    ),
    "ts_relative_bias": lambda y, p: (lambda a, b, e: float(np.sum(e) / np.sum(a)))(
        *_tsr_series(y, p)
    ),
    "ts_runs_test": lambda y, p: _tsr_runs(_tsr_series(y, p)[2]),
    "ts_seasonal_amplitude": lambda y, p: float(np.ptp(_tsr_seasonal(_tsr_series(y, p)[0])[0])),
    "ts_seasonal_phase": lambda y, p: float(np.argmax(_tsr_seasonal(_tsr_series(y, p)[0])[0])),
    "ts_seasonality_strength": lambda y, p: (
        lambda a: float(
            1.0
            - np.var(
                a
                - np.tile(_tsr_seasonal(a)[0], int(np.ceil(a.size / _tsr_seasonal(a)[1])))[: a.size]
            )
            / np.var(a)
        )
    )(_tsr_series(y, p)[0]),
    "ts_sharpness": lambda y, p: (
        lambda a, b, e: float(2.0 * stats.norm.ppf(0.95) * _tsr_sigma(a, b))
    )(*_tsr_series(y, p)),
    "ts_slope": lambda y, p: _tsr_ols(np.arange(np.asarray(y).size), _tsr_series(y, p)[0])[0],
    "ts_spectral_entropy_ts": lambda y, p: (
        lambda spectrum: float(
            -np.sum((lambda q: q[q > 0] * np.log2(q[q > 0]))(spectrum / spectrum.sum()))
            / math.log2(np.count_nonzero(spectrum))
        )
    )(_tsr_spectrum(_tsr_series(y, p)[2])),
    "ts_spectral_flatness": lambda y, p: (
        lambda spectrum: float(
            np.exp(np.mean(np.log(spectrum[spectrum > 0]))) / np.mean(spectrum[spectrum > 0])
        )
    )(_tsr_spectrum(_tsr_series(y, p)[2])),
    "ts_theil_u1": lambda y, p: (
        lambda a, b, e: float(
            np.sqrt(np.mean(e**2)) / (np.sqrt(np.mean(a**2)) + np.sqrt(np.mean(b**2)))
        )
    )(*_tsr_series(y, p)),
    "ts_theil_u2": lambda y, p: (
        lambda a, b, e: float(
            np.sqrt(np.mean((b[1:] - a[1:]) ** 2)) / np.sqrt(np.mean(np.diff(a) ** 2))
        )
    )(*_tsr_series(y, p)),
    "ts_theil_u2_naive": lambda y, p: (
        lambda a, b, e: float(
            np.sqrt(np.mean((b[1:] - a[1:]) ** 2)) / np.sqrt(np.mean((a[:-1] - a[1:]) ** 2))
        )
    )(*_tsr_series(y, p)),
    "ts_tracking_signal_smoothed": lambda y, p: (
        lambda e: (lambda smoothed: float(np.sum(smoothed) / np.mean(np.abs(smoothed))))(
            np.convolve(e, np.ones(3) / 3.0, mode="valid")
        )
    )(_tsr_series(y, p)[2]),
    "ts_trend_strength": lambda y, p: (lambda a: float(1.0 - np.var(_tsr_trend(a)) / np.var(a)))(
        _tsr_series(y, p)[0]
    ),
    "ts_trough_distance": lambda y, p: (
        lambda a, b, e: float(abs(int(np.argmin(a)) - int(np.argmin(b))))
    )(*_tsr_series(y, p)),
    "ts_turning_point_accuracy": lambda y, p: (
        lambda a, b, e: float(
            np.mean((np.diff(np.sign(np.diff(a))) != 0) == (np.diff(np.sign(np.diff(b))) != 0))
        )
    )(*_tsr_series(y, p)),
    "ts_white_noise_ratio": lambda y, p: (lambda e: float(np.var(e) / np.var(np.diff(e))))(
        _tsr_series(y, p)[2]
    ),
    "ts_winkler_score": lambda y, p: _tsr_interval_mean(*_tsr_series(y, p)[:2]),
    "ts_zero_crossing_rate": lambda y, p: (
        lambda e: float(np.mean(np.sign(e[1:]) != np.sign(e[:-1])))
    )(_tsr_series(y, p)[2]),
}

for _ts_name, _ts_ref in _TS_CHECKS.items():
    add(_ts_name, "series", _ts_ref)


# ---------------------------------------------------------------------------
# String distances and the remaining ranking metrics
#
# The string fixture is one phrase with a three-letter word swapped, so every
# alignment has a non-trivial edit script.  The edit distances are written as
# full dynamic-programming tables rather than the rolling rows the library
# keeps, so an indexing slip cannot agree with itself.  The gram and token
# measures use the same *sets* of distinct units the catalog defines, and the
# Soundex code is written from the census rule (keep the first letter, encode
# the consonants, collapse adjacent equal digits, ignore h and w).
# ---------------------------------------------------------------------------
_ST_EPS = 1e-12


def _st_levenshtein(a, b):
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        table[i][0] = i
    for j in range(len(b) + 1):
        table[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            table[i][j] = min(
                table[i - 1][j] + 1,
                table[i][j - 1] + 1,
                table[i - 1][j - 1] + (a[i - 1] != b[j - 1]),
            )
    return table[len(a)][len(b)]


def _st_damerau(a, b):
    la, lb = len(a), len(b)
    inf = la + lb
    table = [[inf] * (lb + 2) for _ in range(la + 2)]
    for i in range(la + 1):
        table[i + 1][0] = inf
        table[i + 1][1] = i
    for j in range(lb + 1):
        table[0][j + 1] = inf
        table[1][j + 1] = j
    last = {}
    for i in range(1, la + 1):
        db = 0
        for j in range(1, lb + 1):
            i1 = last.get(b[j - 1], 0)
            j1 = db
            cost = 0 if a[i - 1] == b[j - 1] else 1
            if cost == 0:
                db = j
            table[i + 1][j + 1] = min(
                table[i][j] + cost,
                table[i + 1][j] + 1,
                table[i][j + 1] + 1,
                table[i1][j1] + (i - i1 - 1) + 1 + (j - j1 - 1),
            )
        last[a[i - 1]] = i
    return table[la + 1][lb + 1]


def _st_jaro(a, b):
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    window = max(la, lb) // 2 - 1
    matched_a = [False] * la
    matched_b = [False] * lb
    matches = 0
    for i in range(la):
        for j in range(max(0, i - window), min(i + window + 1, lb)):
            if not matched_b[j] and b[j] == a[i]:
                matched_a[i] = matched_b[j] = True
                matches += 1
                break
    if matches == 0:
        return 0.0
    order_a = [a[i] for i in range(la) if matched_a[i]]
    order_b = [b[j] for j in range(lb) if matched_b[j]]
    half = sum(1 for x, y in zip(order_a, order_b) if x != y) // 2
    return (matches / la + matches / lb + (matches - half) / matches) / 3.0


def _st_lcs(a, b):
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            table[i][j] = (
                table[i - 1][j - 1] + 1
                if a[i - 1] == b[j - 1]
                else max(table[i - 1][j], table[i][j - 1])
            )
    return table[len(a)][len(b)]


def _st_longest_substring(a, b):
    best = 0
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                table[i][j] = table[i - 1][j - 1] + 1
                best = max(best, table[i][j])
    return best


def _st_needleman_wunsch(a, b):
    la, lb = len(a), len(b)
    table = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(1, la + 1):
        table[i][0] = -i
    for j in range(1, lb + 1):
        table[0][j] = -j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            table[i][j] = max(
                table[i - 1][j - 1] + (1 if a[i - 1] == b[j - 1] else -1),
                table[i - 1][j] - 1,
                table[i][j - 1] - 1,
            )
    return table[la][lb]


def _st_smith_waterman(a, b):
    la, lb = len(a), len(b)
    table = [[0] * (lb + 1) for _ in range(la + 1)]
    best = 0
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            table[i][j] = max(
                0,
                table[i - 1][j - 1] + (2 if a[i - 1] == b[j - 1] else -1),
                table[i - 1][j] - 1,
                table[i][j - 1] - 1,
            )
            best = max(best, table[i][j])
    return best


def _st_grams(text, n):
    if len(text) < n:
        return {text} if text else set()
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def _st_tokens(text):
    return set(text.lower().split())


_ST_SOUNDEX = {
    **{c: "1" for c in "bfpv"},
    **{c: "2" for c in "cgjkqsxz"},
    **{c: "3" for c in "dt"},
    "l": "4",
    **{c: "5" for c in "mn"},
    "r": "6",
}


def _st_soundex(text):
    letters = [c for c in text.lower() if c.isalpha()]
    if not letters:
        return "0000"
    code = letters[0].upper()
    previous = _ST_SOUNDEX.get(letters[0], "")
    for ch in letters[1:]:
        digit = _ST_SOUNDEX.get(ch, "")
        if digit and digit != previous:
            code += digit
        if ch not in "hw":
            previous = digit
    return (code + "000")[:4]


def _st_pair(y, p):
    return str(y), str(p)


def _st_prefix_count(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


_ST_CHECKS = {
    "damerau_levenshtein_distance": lambda y, p: float(_st_damerau(*_st_pair(y, p))),
    "jaro_distance": lambda y, p: float(1.0 - _st_jaro(*_st_pair(y, p))),
    "jaro_winkler_distance": lambda y, p: (
        lambda a, b, base: float(1.0 - (base + min(_st_prefix_count(a, b), 4) * 0.1 * (1.0 - base)))
    )(*_st_pair(y, p), _st_jaro(*_st_pair(y, p))),
    "lcs_distance": lambda y, p: (lambda a, b: float(len(a) + len(b) - 2.0 * _st_lcs(a, b)))(
        *_st_pair(y, p)
    ),
    "longest_common_substring_distance": lambda y, p: (
        lambda a, b: float(max(len(a), len(b)) - _st_longest_substring(a, b))
    )(*_st_pair(y, p)),
    "needleman_wunsch_distance": lambda y, p: (
        lambda a, b: float(1.0 - _st_needleman_wunsch(a, b) / max(len(a), len(b), 1))
    )(*_st_pair(y, p)),
    "smith_waterman_distance": lambda y, p: (
        lambda a, b: float(1.0 - _st_smith_waterman(a, b) / (2.0 * max(len(a), len(b), 1)))
    )(*_st_pair(y, p)),
    "prefix_distance": lambda y, p: (
        lambda a, b: float(1.0 - _st_prefix_count(a, b) / max(len(a), len(b), 1))
    )(*_st_pair(y, p)),
    "suffix_distance": lambda y, p: (
        lambda a, b: float(1.0 - _st_prefix_count(a[::-1], b[::-1]) / max(len(a), len(b), 1))
    )(*_st_pair(y, p)),
    "soundex_distance": lambda y, p: (
        lambda a, b: float(0.0 if _st_soundex(a) == _st_soundex(b) else 1.0)
    )(*_st_pair(y, p)),
    "token_jaccard_distance": lambda y, p: (
        lambda a, b: float(
            1.0 - len(_st_tokens(a) & _st_tokens(b)) / len(_st_tokens(a) | _st_tokens(b))
        )
    )(*_st_pair(y, p)),
    "token_dice_distance": lambda y, p: (
        lambda a, b: float(
            1.0
            - 2.0 * len(_st_tokens(a) & _st_tokens(b)) / (len(_st_tokens(a)) + len(_st_tokens(b)))
        )
    )(*_st_pair(y, p)),
    "token_cosine_distance": lambda y, p: (
        lambda a, b: float(
            1.0
            - len(_st_tokens(a) & _st_tokens(b))
            / math.sqrt(len(_st_tokens(a)) * len(_st_tokens(b)))
        )
    )(*_st_pair(y, p)),
    "token_set_ratio_distance": lambda y, p: (
        lambda a, b: float(
            1.0
            - 2.0 * len(_st_tokens(a) & _st_tokens(b)) / (len(_st_tokens(a)) + len(_st_tokens(b)))
        )
    )(*_st_pair(y, p)),
    "token_sort_ratio_distance": lambda y, p: (
        lambda a, b: float(
            1.0
            - 2.0
            * _st_lcs(" ".join(sorted(a.split())), " ".join(sorted(b.split())))
            / (len(a) + len(b))
        )
    )(*_st_pair(y, p)),
}


def _st_gram_ref(y, p, n, kind):
    a, b = _st_pair(y, p)
    ga, gb = _st_grams(a, n), _st_grams(b, n)
    if kind == "cosine":
        if not ga or not gb:
            return 1.0
        return float(1.0 - len(ga & gb) / math.sqrt(len(ga) * len(gb)))
    if kind == "dice":
        return float(1.0 - 2.0 * len(ga & gb) / (len(ga) + len(gb)))
    if kind == "jaccard":
        return float(1.0 - len(ga & gb) / len(ga | gb))
    return float(len(ga ^ gb))


for _st_size in (2, 3):
    for _st_kind in ("cosine", "dice", "jaccard"):
        _ST_CHECKS[f"ngram_{_st_kind}_{_st_size}"] = lambda y, p, n=_st_size, k=_st_kind: (
            _st_gram_ref(y, p, n, k)
        )
    _ST_CHECKS[f"qgram_distance_{_st_size}"] = lambda y, p, n=_st_size: _st_gram_ref(
        y, p, n, "qgram"
    )


for _st_name, _st_ref in _ST_CHECKS.items():
    add(_st_name, "strings", _st_ref)

add(
    "harmonic_euclidean",
    "vectors",
    lambda y, p: float(
        np.sqrt(
            np.sum(
                2.0
                * (np.asarray(y, float).ravel() - np.asarray(p, float).ravel()) ** 2
                / np.maximum(
                    np.abs(np.asarray(y, float).ravel()) + np.abs(np.asarray(p, float).ravel()),
                    1e-12,
                )
            )
        )
    ),
)

add("coverage_error", "multilabel", skm.coverage_error)
add(
    "label_ranking_average_precision",
    "multilabel",
    skm.label_ranking_average_precision_score,
)
add("label_ranking_loss", "multilabel", skm.label_ranking_loss)


REFERENCE_CHECKS = list(CHECKS)


def reference_names() -> set[str]:
    """Names covered by an independent reference implementation."""
    return {name for name, _, _ in REFERENCE_CHECKS}
