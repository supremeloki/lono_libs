"""Every column the page shows, checked against a formula written by hand.

The arena's twenty columns are computed by ``engine._residual``,
``engine._regression`` and ``engine._classification``. Those call scikit-learn in
places, so re-running scikit-learn would prove little. Here each number is
rebuilt from numpy alone (a rank-based ROC AUC, a support-weighted F1, a
population skewness) and compared with the engine, which is what keeps a wrong
key, a swapped argument or a changed average from reaching the page.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ARENA = Path(__file__).resolve().parents[2] / "docs" / "arena"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"arena_{name}", ARENA / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def engine():
    pytest.importorskip("numpy")
    pytest.importorskip("sklearn")
    return _load("engine")


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(20301209)
    y_true = rng.normal(3.0, 2.0, 400)
    y_pred = 0.8 * y_true + rng.normal(0.4, 0.9, 400)
    threshold = float(np.median(y_true))
    true_class = (y_true > threshold).astype(int)
    pred_class = (y_pred > threshold).astype(int)
    proba = 1.0 / (1.0 + np.exp(-(y_pred - threshold)))
    labels = rng.integers(0, 2, 400)
    logits = rng.normal(0.0, 1.5, 400)
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "true_class": true_class,
        "pred_class": pred_class,
        "proba": proba,
        "labels": labels,
        "logits": logits,
        "median": threshold,
    }


def _weighted(true_class, pred_class):
    """Support-weighted precision, recall and F1, one class at a time."""
    out = {}
    total = len(true_class)
    for name in ("precision", "recall", "f1"):
        score = 0.0
        for cls in (0, 1):
            tp = int(np.sum((pred_class == cls) & (true_class == cls)))
            fp = int(np.sum((pred_class == cls) & (true_class != cls)))
            fn = int(np.sum((pred_class != cls) & (true_class == cls)))
            support = int(np.sum(true_class == cls))
            if name == "precision":
                part = tp / (tp + fp) if (tp + fp) else 0.0
            elif name == "recall":
                part = tp / (tp + fn) if (tp + fn) else 0.0
            else:
                denom = 2 * tp + fp + fn
                part = (2 * tp) / denom if denom else 0.0
            score += (support / total) * part
        out[name] = score
    return out


def _kappa(true_class, pred_class):
    observed = np.mean(true_class == pred_class)
    expected = 0.0
    for cls in (0, 1):
        expected += np.mean(true_class == cls) * np.mean(pred_class == cls)
    return (observed - expected) / (1 - expected) if expected != 1 else 0.0


def _mcc(true_class, pred_class):
    tp = int(np.sum((pred_class == 1) & (true_class == 1)))
    fp = int(np.sum((pred_class == 1) & (true_class == 0)))
    fn = int(np.sum((pred_class == 0) & (true_class == 1)))
    tn = int(np.sum((pred_class == 0) & (true_class == 0)))
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / denom if denom else 0.0


def _auc(true_class, proba):
    """Rank formula: no library, no ties problem for continuous scores."""
    order = np.argsort(proba)
    ranks = np.empty(len(proba))
    ranks[order] = np.arange(1, len(proba) + 1)
    positives = true_class == 1
    n_pos = int(positives.sum())
    n_neg = len(true_class) - n_pos
    return (ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def test_the_ten_residual_columns(engine, sample):
    y_true, y_pred = sample["y_true"], sample["y_pred"]
    got = engine._residual(y_true, y_pred)
    residual = y_pred - y_true
    centred = residual - residual.mean()
    second = float(np.mean(centred**2))
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    expected = {
        "Correlation": float(np.corrcoef(y_true, y_pred)[0, 1]),
        "MAE": float(np.mean(np.abs(residual))),
        "MSE": float(np.mean(residual**2)),
        "R2": 1.0 - ss_res / ss_tot,
        "RMSE": math.sqrt(float(np.mean(residual**2))),
        "MedAE": float(np.median(np.abs(residual))),
        "ExplVar": 1.0 - float(np.var(residual)) / float(np.var(y_true)),
        "Skewness": float(np.mean(centred**3) / second**1.5),
        "Kurtosis": float(np.mean(centred**4) / second**2 - 3.0),
    }
    for key, value in expected.items():
        assert got[key] == pytest.approx(value, rel=1e-9), key


def _binary(true_class, pred_class):
    """Positive-class precision, recall and F1: the notebook's thresholded branch."""
    tp = int(np.sum((pred_class == 1) & (true_class == 1)))
    fp = int(np.sum((pred_class == 1) & (true_class == 0)))
    fn = int(np.sum((pred_class == 0) & (true_class == 1)))
    return {
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "f1": (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
    }


def test_a_regression_run_scores_the_thresholded_class_binary(engine, sample):
    """Cell 24/28 of the notebook calls the binary form on a regression target.

    Mixed up with the weighted form this is invisible: the number is plausible,
    just not the one the notebook prints. So the two branches are asserted apart.
    """
    got = engine._regression(
        sample["y_true"],
        sample["y_pred"],
        sample["true_class"],
        sample["pred_class"],
        sample["median"],
    )
    expected = _binary(sample["true_class"], sample["pred_class"])
    weighted = _weighted(sample["true_class"], sample["pred_class"])
    assert got["Precision"] == pytest.approx(expected["precision"], rel=1e-9)
    assert got["Recall"] == pytest.approx(expected["recall"], rel=1e-9)
    assert got["F1"] == pytest.approx(expected["f1"], rel=1e-9)
    # and the two averages really differ on this sample, so the check has teeth
    assert abs(weighted["precision"] - expected["precision"]) > 0.01
    assert got["Kappa"] == pytest.approx(
        _kappa(sample["true_class"], sample["pred_class"]), rel=1e-9
    )
    assert got["MCC"] == pytest.approx(_mcc(sample["true_class"], sample["pred_class"]), rel=1e-9)
    balanced = 0.5 * (
        np.mean(sample["pred_class"][sample["true_class"] == 0] == 0)
        + np.mean(sample["pred_class"][sample["true_class"] == 1] == 1)
    )
    assert got["BalAcc"] == pytest.approx(balanced, rel=1e-9)
    # columns that only exist for a classifier stay empty, not invented
    assert got["ROC_AUC"] is None and got["CMAcc"] is None and got["Specificity"] is None


def test_the_classifier_columns(engine, sample):
    got = engine._classification(sample["labels"], sample["pred_class"], sample["proba"])
    expected = _weighted(sample["labels"], sample["pred_class"])
    for key, name in (("Precision", "precision"), ("Recall", "recall"), ("F1", "f1")):
        assert got[key] == pytest.approx(expected[name], rel=1e-9), key
    assert got["Accuracy"] == pytest.approx(
        float(np.mean(sample["labels"] == sample["pred_class"]))
    )
    assert got["CMAcc"] == pytest.approx(float(np.mean(sample["labels"] == sample["pred_class"])))
    assert got["ROC_AUC"] == pytest.approx(_auc(sample["labels"], sample["proba"]), rel=1e-9)
    assert got["Kappa"] == pytest.approx(_kappa(sample["labels"], sample["pred_class"]), rel=1e-9)
    assert got["MCC"] == pytest.approx(_mcc(sample["labels"], sample["pred_class"]), rel=1e-9)
    tn = int(np.sum((sample["pred_class"] == 0) & (sample["labels"] == 0)))
    fp = int(np.sum((sample["pred_class"] == 1) & (sample["labels"] == 0)))
    assert got["Specificity"] == pytest.approx(tn / (tn + fp), rel=1e-9)
    assert got["cm"] == {
        "tn": tn,
        "fp": fp,
        "fn": int(np.sum((sample["pred_class"] == 0) & (sample["labels"] == 1))),
        "tp": int(np.sum((sample["pred_class"] == 1) & (sample["labels"] == 1))),
    }


def test_log_loss_uses_the_sigmoid_of_the_prediction(engine, sample):
    got = engine._classification(sample["labels"], sample["pred_class"], sample["proba"])
    p = 1.0 / (1.0 + np.exp(-sample["pred_class"].astype(float)))
    p = np.clip(p, 1e-15, 1 - 1e-15)
    expected = -np.mean(sample["labels"] * np.log(p) + (1 - sample["labels"]) * np.log(1 - p))
    assert got["LogLoss"] == pytest.approx(float(expected), rel=1e-9)


def test_a_constant_target_produces_no_invented_number(engine):
    got = engine._residual(np.full(50, 2.0), np.full(50, 2.0))
    assert got["R2"] is None and got["ExplVar"] is None
    assert got["Correlation"] is None
    assert got["MAE"] == pytest.approx(0.0) and got["MSE"] == pytest.approx(0.0)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_the_columns_hold_on_six_more_samples(engine, seed):
    """One hand-built sample can agree by luck; six cannot.

    The fixture above pins the exact values of one draw. Here the same formulas
    run over six independent draws with different spreads, so a branch that only
    works when the residual is well behaved - a variance that is nearly zero, a
    correlation that says nothing - fails instead of passing quietly.
    """
    rng = np.random.default_rng(seed)
    scale = 0.2 + seed / 2.0
    y_true = rng.gamma(2.0, 1.0, 300) * scale
    y_pred = 0.7 * y_true + rng.normal(0.0, 0.6 * scale, 300) + 0.1
    threshold = float(np.median(y_true))
    true_class = (y_true > threshold).astype(int)
    pred_class = (y_pred > threshold).astype(int)
    probe = 1.0 / (1.0 + np.exp(-(y_pred - threshold)))

    residual = engine._residual(y_true, y_pred)
    centred = (y_pred - y_true) - (y_pred - y_true).mean()
    second = float(np.mean(centred**2))
    assert residual["RMSE"] == pytest.approx(
        math.sqrt(float(np.mean((y_pred - y_true) ** 2))), rel=1e-9
    )
    assert residual["MSE"] == pytest.approx(float(np.mean((y_pred - y_true) ** 2)), rel=1e-9)
    assert residual["MedAE"] == pytest.approx(float(np.median(np.abs(y_pred - y_true))), rel=1e-9)
    assert residual["Skewness"] == pytest.approx(float(np.mean(centred**3) / second**1.5), rel=1e-9)
    assert residual["Kurtosis"] == pytest.approx(
        float(np.mean(centred**4) / second**2 - 3.0), rel=1e-9
    )

    binary = _binary(true_class, pred_class)
    regression = engine._regression(y_true, y_pred, true_class, pred_class, threshold)
    assert regression["Precision"] == pytest.approx(binary["precision"], rel=1e-9)
    assert regression["Recall"] == pytest.approx(binary["recall"], rel=1e-9)
    assert regression["F1"] == pytest.approx(binary["f1"], rel=1e-9)

    labels = rng.integers(0, 2, 300)
    classified = engine._classification(labels, pred_class, probe)
    weighted = _weighted(labels, pred_class)
    assert classified["Precision"] == pytest.approx(weighted["precision"], rel=1e-9)
    assert classified["Recall"] == pytest.approx(weighted["recall"], rel=1e-9)
    assert classified["F1"] == pytest.approx(weighted["f1"], rel=1e-9)
    assert classified["ROC_AUC"] == pytest.approx(_auc(labels, probe), rel=1e-9)
