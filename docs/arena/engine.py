"""Dataset intake, preparation and real scoring of the thousand configurations.

Every number the dashboard shows comes from this module: no metric is written by
hand.  A dataset is a numeric table plus one target column; classification
metrics use the target binarised at its median (or as-is when it is already
0/1), regression metrics use the target as a number.  That is the same split the
notebook itself makes between its two model families.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

#: (key, label, section, source, target, formula, applies)
METRICS: List[Dict[str, Any]] = [
    {
        "key": "Accuracy",
        "label": "Accuracy",
        "section": 1,
        "source": "notebook",
        "target": 0.98,
        "formula": "mean(y_pred == y_true), exact match",
        "applies": "both",
    },
    {
        "key": "Correlation",
        "label": "Correlation",
        "section": 2,
        "source": "notebook",
        "target": 0.98,
        "formula": "np.corrcoef(y_true, y_pred)[0, 1]",
        "applies": "both",
    },
    {
        "key": "MAE",
        "label": "MAE",
        "section": 3,
        "source": "notebook",
        "target": 0.01,
        "formula": "mean|y_true - y_pred|",
        "applies": "both",
    },
    {
        "key": "MSE",
        "label": "MSE",
        "section": 4,
        "source": "notebook",
        "target": 0.01,
        "formula": "mean((y_true - y_pred)^2)",
        "applies": "both",
    },
    {
        "key": "R2",
        "label": "R\u00b2",
        "section": 5,
        "source": "notebook",
        "target": 1.0,
        "formula": "1 - SS_res / SS_tot",
        "applies": "both",
    },
    {
        "key": "Skewness",
        "label": "Skewness",
        "section": 6,
        "source": "notebook",
        "target": 0.0,
        "formula": "skew(y_pred - y_true)",
        "applies": "both",
    },
    {
        "key": "Kurtosis",
        "label": "Kurtosis",
        "section": 7,
        "source": "notebook",
        "target": 3.0,
        "formula": "kurtosis(y_pred - y_true), excess",
        "applies": "both",
    },
    {
        "key": "ROC_AUC",
        "label": "ROC-AUC",
        "section": 8,
        "source": "notebook",
        "target": 0.98,
        "formula": "roc_auc_score(y_true, predict_proba)",
        "applies": "classification",
    },
    {
        "key": "Precision",
        "label": "Precision",
        "section": 9,
        "source": "notebook",
        "target": 1.0,
        "formula": "precision_score(..., average='weighted') · binary on a thresholded target",
        "applies": "both",
    },
    {
        "key": "Recall",
        "label": "Recall",
        "section": 10,
        "source": "notebook",
        "target": 1.0,
        "formula": "recall_score(..., average='weighted') · binary on a thresholded target",
        "applies": "both",
    },
    {
        "key": "F1",
        "label": "F1",
        "section": 11,
        "source": "notebook",
        "target": 1.0,
        "formula": "f1_score(..., average='weighted') · binary on a thresholded target",
        "applies": "both",
    },
    {
        "key": "Kappa",
        "label": "Kappa",
        "section": 12,
        "source": "notebook",
        "target": 1.0,
        "formula": "cohen_kappa_score(y_true, y_pred)",
        "applies": "both",
    },
    {
        "key": "BalAcc",
        "label": "Bal. acc.",
        "section": 13,
        "source": "notebook",
        "target": 1.0,
        "formula": "balanced_accuracy_score(y_true, y_pred)",
        "applies": "both",
    },
    {
        "key": "MCC",
        "label": "MCC",
        "section": 14,
        "source": "notebook",
        "target": 1.0,
        "formula": "matthews_corrcoef(y_true, y_pred)",
        "applies": "both",
    },
    {
        "key": "LogLoss",
        "label": "Log loss",
        "section": 15,
        "source": "notebook",
        "target": 0.0,
        "formula": "log_loss(y_true, sigmoid(y_pred))",
        "applies": "both",
    },
    {
        "key": "CMAcc",
        "label": "CM acc.",
        "section": 16,
        "source": "notebook",
        "target": 1.0,
        "formula": "(TP + TN) / total",
        "applies": "classification",
    },
    {
        "key": "RMSE",
        "label": "RMSE",
        "section": None,
        "source": "added",
        "target": 0.01,
        "formula": "sqrt(MSE)",
        "applies": "both",
    },
    {
        "key": "MedAE",
        "label": "MedAE",
        "section": None,
        "source": "added",
        "target": 0.01,
        "formula": "median|y_true - y_pred|",
        "applies": "both",
    },
    {
        "key": "ExplVar",
        "label": "Expl. var.",
        "section": None,
        "source": "added",
        "target": 1.0,
        "formula": "1 - Var(residual) / Var(y_true)",
        "applies": "both",
    },
    {
        "key": "Specificity",
        "label": "Specificity",
        "section": None,
        "source": "added",
        "target": 1.0,
        "formula": "TN / (TN + FP)",
        "applies": "classification",
    },
]

#: Section 17 of the notebook combines seven of the metrics above.
COMBINE_KEYS = ["Accuracy", "Correlation", "MAE", "MSE", "R2", "Skewness", "Kurtosis"]

SCHEMES: Dict[str, Dict[str, float]] = {
    "Balanced": {
        "Accuracy": 0.20,
        "Correlation": 0.20,
        "MAE": 0.15,
        "MSE": 0.15,
        "R2": 0.20,
        "Skewness": 0.05,
        "Kurtosis": 0.05,
    },
    "Accuracy_Focus": {
        "Accuracy": 0.40,
        "Correlation": 0.10,
        "MAE": 0.10,
        "MSE": 0.10,
        "R2": 0.20,
        "Skewness": 0.05,
        "Kurtosis": 0.05,
    },
    "Error_Focus": {
        "Accuracy": 0.10,
        "Correlation": 0.10,
        "MAE": 0.30,
        "MSE": 0.30,
        "R2": 0.10,
        "Skewness": 0.05,
        "Kurtosis": 0.05,
    },
    "Distribution_Focus": {
        "Accuracy": 0.10,
        "Correlation": 0.10,
        "MAE": 0.10,
        "MSE": 0.10,
        "R2": 0.20,
        "Skewness": 0.20,
        "Kurtosis": 0.20,
    },
    "Correlation_Focus": {
        "Accuracy": 0.10,
        "Correlation": 0.40,
        "MAE": 0.10,
        "MSE": 0.10,
        "R2": 0.20,
        "Skewness": 0.05,
        "Kurtosis": 0.05,
    },
    "R2_Focus": {
        "Accuracy": 0.10,
        "Correlation": 0.10,
        "MAE": 0.10,
        "MSE": 0.10,
        "R2": 0.40,
        "Skewness": 0.10,
        "Kurtosis": 0.10,
    },
    "Error_Distribution": {
        "Accuracy": 0.10,
        "Correlation": 0.10,
        "MAE": 0.20,
        "MSE": 0.20,
        "R2": 0.10,
        "Skewness": 0.15,
        "Kurtosis": 0.15,
    },
}


@dataclass
class Dataset:
    id: str
    name: str
    sha256: str
    rows: int
    features: List[str]
    candidates: List[str]
    preview: List[Dict[str, Any]]
    missing: Dict[str, int]
    frame: Any = field(repr=False, default=None)


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def describe_bytes(raw: bytes, name: str) -> Dataset:
    frame = pd.read_csv(io.BytesIO(raw))
    if frame.empty:
        raise ValueError("the file has no rows")
    numeric = frame.select_dtypes(include=[np.number])
    if numeric.shape[1] < 2:
        raise ValueError("need at least two numeric columns: features and a target")
    missing = {
        column: int(frame[column].isna().sum())
        for column in frame.columns
        if frame[column].isna().any()
    }
    preview = json.loads(frame.head(8).to_json(orient="records"))
    return Dataset(
        id="ds_" + _digest(raw)[:12],
        name=name,
        sha256=_digest(raw),
        rows=int(frame.shape[0]),
        features=[c for c in numeric.columns],
        candidates=[c for c in frame.columns],
        preview=preview,
        missing=missing,
        frame=frame,
    )


def synthetic_frame() -> pd.DataFrame:
    """The notebook's own data recipe, as a table so step 1 can show it."""
    rng = np.random.RandomState(42)
    x = rng.randn(1000, 5)
    y = np.sum(x, axis=1) + rng.randn(1000) * 0.1
    frame = pd.DataFrame(x, columns=[f"x{i + 1}" for i in range(5)])
    frame["target"] = y
    return frame


def prepare(frame: pd.DataFrame, target: str, test_size: float = 0.2) -> Dict[str, Any]:
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    numeric = frame.select_dtypes(include=[np.number])
    if target not in numeric.columns:
        raise ValueError(f"{target!r} is not a numeric column")
    features = [c for c in numeric.columns if c != target]
    data = frame[features + [target]].dropna(subset=[target]).copy()
    if len(data) < 6:
        raise ValueError(
            "need at least 6 rows with a target value; "
            f"this table has {len(data)} with {target!r} filled in"
        )
    if len(data) > 20000:
        data = data.sample(20000, random_state=42)
    for column in features:
        if data[column].isna().any():
            data[column] = data[column].fillna(data[column].median())

    x = data[features].to_numpy(dtype=float)
    y = data[target].to_numpy(dtype=float)
    # Small tables get a larger hold-out so the test side is never a single row.
    split = 0.34 if len(data) < 20 else test_size
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=split, random_state=42)
    scaler = StandardScaler().fit(x_train)
    x_train = scaler.transform(x_train)
    x_test = scaler.transform(x_test)
    # Expanding a handful of rows into interactions only fits noise.
    poly_degree = 2 if len(features) <= 8 and x_train.shape[0] >= 50 else 1
    if poly_degree == 2:
        poly = PolynomialFeatures(degree=2, include_bias=False).fit(x_train)
        x_train = poly.transform(x_train)
        x_test = poly.transform(x_test)

    unique = np.unique(y)
    if unique.size <= 2 and set(unique.tolist()) <= {0.0, 1.0}:
        y_train_class = y_train.astype(int)
        y_test_class = y_test.astype(int)
        task = "classification"
    else:
        median = float(np.median(y_train))
        y_train_class = (y_train > median).astype(int)
        y_test_class = (y_test > median).astype(int)
        task = "classification" if unique.size <= 10 else "regression"

    return {
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_train_class": y_train_class,
        "y_test_class": y_test_class,
        "task": task,
        "features_in": len(features),
        "features_out": x_train.shape[1],
        "poly_degree": poly_degree,
        "rows_train": int(x_train.shape[0]),
        "rows_test": int(x_test.shape[0]),
        "target_unique": int(unique.size),
        "target_min": float(np.min(y)),
        "target_max": float(np.max(y)),
    }


# ---------------------------------------------------------------- metrics


def _safe(fn) -> Optional[float]:
    try:
        value = float(fn())
    except Exception:  # noqa: BLE001 - the notebook skips these rows as well
        return None
    return None if (math.isnan(value) or math.isinf(value)) else value


def _pearson(a, b) -> Optional[float]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _skew(values: np.ndarray) -> Optional[float]:
    c = values - values.mean()
    m2 = float(np.mean(c**2))
    return None if m2 == 0 else float(np.mean(c**3) / m2**1.5)


def _kurt(values: np.ndarray) -> Optional[float]:
    c = values - values.mean()
    m2 = float(np.mean(c**2))
    return None if m2 == 0 else float(np.mean(c**4) / m2**2 - 3.0)


def _residual(y_true, y_pred) -> Dict[str, Optional[float]]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residual = y_pred - y_true
    mse = float(np.mean(residual**2))
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    var_true = float(np.var(y_true))
    return {
        "Accuracy": _safe(lambda: np.mean(y_true == y_pred)),
        "Correlation": _pearson(y_true, y_pred),
        "MAE": float(np.mean(np.abs(residual))),
        "MSE": mse,
        "R2": (1.0 - ss_res / ss_tot) if ss_tot else None,
        "Skewness": _skew(residual),
        "Kurtosis": _kurt(residual),
        "RMSE": math.sqrt(mse),
        "MedAE": float(np.median(np.abs(residual))),
        "ExplVar": (1.0 - float(np.var(residual)) / var_true) if var_true else None,
    }


def _sigmoid(values) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(values, dtype=float), -60, 60)))


def _proba(model, x) -> np.ndarray:
    try:
        proba = model.predict_proba(x)
        if proba.ndim == 2 and proba.shape[1] > 1:
            return np.asarray(proba[:, 1], dtype=float)
    except (AttributeError, NotImplementedError):
        pass
    try:
        return _sigmoid(np.asarray(model.decision_function(x)).ravel())
    except (AttributeError, NotImplementedError):
        return np.asarray(model.predict(x), dtype=float)


def _classification(y_true, y_pred, proba) -> Dict[str, Optional[float]]:
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        cohen_kappa_score,
        confusion_matrix,
        f1_score,
        log_loss,
        matthews_corrcoef,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    out = _residual(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out.update(
        {
            "ROC_AUC": _safe(lambda: roc_auc_score(y_true, proba)),
            "Precision": _safe(
                lambda: precision_score(y_true, y_pred, average="weighted", zero_division=0)
            ),
            "Recall": _safe(
                lambda: recall_score(y_true, y_pred, average="weighted", zero_division=0)
            ),
            "F1": _safe(lambda: f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "Kappa": _safe(lambda: cohen_kappa_score(y_true, y_pred)),
            "BalAcc": _safe(lambda: balanced_accuracy_score(y_true, y_pred)),
            "MCC": _safe(lambda: matthews_corrcoef(y_true, y_pred)),
            "LogLoss": _safe(lambda: log_loss(y_true, _sigmoid(y_pred), labels=[0, 1])),
            "CMAcc": _safe(lambda: accuracy_score(y_true, y_pred)),
            "Specificity": _safe(lambda: tn / (tn + fp) if (tn + fp) else 0.0),
        }
    )
    out["cm"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}  # type: ignore[assignment]
    return out


def _regression(y_true, y_pred, y_true_class, y_pred_class, median) -> Dict[str, Optional[float]]:
    from sklearn.metrics import (
        balanced_accuracy_score,
        cohen_kappa_score,
        f1_score,
        log_loss,
        matthews_corrcoef,
        precision_score,
        recall_score,
    )

    out = _residual(y_true, y_pred)
    out.update(
        {
            "ROC_AUC": None,
            "CMAcc": None,
            "Specificity": None,
            "Precision": _safe(
                lambda: precision_score(y_true_class, y_pred_class, zero_division=0)
            ),
            "Recall": _safe(lambda: recall_score(y_true_class, y_pred_class, zero_division=0)),
            "F1": _safe(lambda: f1_score(y_true_class, y_pred_class, zero_division=0)),
            "Kappa": _safe(lambda: cohen_kappa_score(y_true_class, y_pred_class)),
            "BalAcc": _safe(lambda: balanced_accuracy_score(y_true_class, y_pred_class)),
            "MCC": _safe(lambda: matthews_corrcoef(y_true_class, y_pred_class)),
            "LogLoss": _safe(lambda: log_loss(y_true_class, _sigmoid(y_pred))),
        }
    )
    return out


# ---------------------------------------------------------------- scoring


def _init_worker(payload: Dict[str, Any]) -> None:
    global _DATA
    _DATA = payload


def _run_one(entry: Dict[str, Any]) -> Dict[str, Any]:
    data = _DATA
    started = time.time()
    try:
        model = entry["make"](**entry["kwargs"])
        if entry["family"] == "classification":
            model.fit(data["x_train"], data["y_train_class"])
            pred_train = np.asarray(model.predict(data["x_train"]), dtype=float)
            pred_test = np.asarray(model.predict(data["x_test"]), dtype=float)
            proba_train = _proba(model, data["x_train"])
            proba_test = _proba(model, data["x_test"])
            train = _classification(data["y_train_class"], pred_train.astype(int), proba_train)
            test = _classification(data["y_test_class"], pred_test.astype(int), proba_test)
            confusion = test.pop("cm", None)
        else:
            model.fit(data["x_train"], data["y_train"])
            pred_train = np.asarray(model.predict(data["x_train"]), dtype=float)
            pred_test = np.asarray(model.predict(data["x_test"]), dtype=float)
            median = data["median"]
            train = _regression(
                data["y_train"],
                pred_train,
                (data["y_train"] > median).astype(int),
                (pred_train > median).astype(int),
                median,
            )
            test = _regression(
                data["y_test"],
                pred_test,
                (data["y_test"] > median).astype(int),
                (pred_test > median).astype(int),
                median,
            )
            confusion = None
    except Exception as exc:  # noqa: BLE001 - a slot that fails must stay visible
        return {
            "slot": entry["slot"],
            "id": entry["id"],
            "algorithm": entry["algorithm"],
            "catalog": entry.get("catalog") or entry["algorithm"],
            "label": entry["label"],
            "family": entry["family"],
            "params": entry["params"],
            "error": type(exc).__name__,
            "reason": str(exc)[:180],
            "seconds": round(time.time() - started, 3),
        }
    return {
        "slot": entry["slot"],
        "id": entry["id"],
        "algorithm": entry["algorithm"],
        "catalog": entry.get("catalog") or entry["algorithm"],
        "label": entry["label"],
        "family": entry["family"],
        "params": entry["params"],
        "train": {k: _round(v) for k, v in train.items()},
        "test": {k: _round(v) for k, v in test.items()},
        "cm": confusion,
        "seconds": round(time.time() - started, 3),
    }


def _round(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else round(value, 6)
    return value


def run_zoo(
    entries: List[Any], prepared: Dict[str, Any], progress=None, workers: int = 6
) -> List[Dict[str, Any]]:
    payload = dict(prepared)
    payload["median"] = float(np.median(prepared["y_train"]))
    results: List[Dict[str, Any]] = []
    total = len(entries)
    if workers <= 1:
        _init_worker(payload)
        for index, entry in enumerate(entries):
            results.append(_run_one(entry))
            if progress:
                progress(index + 1, total)
        return results

    with ThreadPoolExecutor(max_workers=workers) as pool:
        _init_worker(payload)
        futures = [pool.submit(_run_one, entry) for entry in entries]
        for index, future in enumerate(as_completed(futures)):
            results.append(future.result())
            if progress:
                progress(index + 1, total)
    results.sort(key=lambda row: row["slot"])
    return results


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    from zoo import build_zoo

    frame = synthetic_frame()
    prepared = prepare(frame, "target")
    print(
        "prepared",
        {
            k: v
            for k, v in prepared.items()
            if k not in {"x_train", "x_test", "y_train", "y_test", "y_train_class", "y_test_class"}
        },
    )
    entries = build_zoo()
    subset = entries[: int(__import__("sys").argv[1]) if len(__import__("sys").argv) > 1 else 40]
    started = time.time()
    out = run_zoo(subset, prepared, progress=lambda d, t: None, workers=6)
    elapsed = time.time() - started
    errors = [o for o in out if "error" in o]
    print(
        f"{len(out)} configs in {elapsed:.1f}s  ({elapsed / len(out):.2f}s each)  errors={len(errors)}"
    )
    print("projected 1000:", round(elapsed / len(out) * 1000 / 60, 1), "min")
    for err in errors[:5]:
        print(" ", err)
