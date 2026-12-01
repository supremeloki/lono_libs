"""Backward compatibility with the 1.x class-based API."""

from __future__ import annotations

import numpy as np
import pytest


def test_legacy_classes_are_importable():
    from lono_libs.classification import ROCAUC, Accuracy
    from lono_libs.regression import MAE, R2Score

    assert Accuracy().calculate(np.array([0, 1]), np.array([0, 0])) == 0.5
    assert MAE().calculate(np.array([1.0, 2.0]), np.array([1.0, 4.0])) == 1.0
    assert R2Score().calculate(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) == 1.0
    assert ROCAUC().calculate_from_proba(
        np.array([0, 0, 1, 1]),
        np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]]),
    ) == pytest.approx(1.0)


def test_legacy_submodules_reexport_classes():
    from lono_libs.classification.accuracy import Accuracy
    from lono_libs.regression.correlation import Correlation

    assert Accuracy.name == "Accuracy"
    assert Correlation.name == "Correlation"


def test_legacy_metric_registry():
    import lono_libs as lono

    metrics = lono.get_all_metrics()
    assert "Accuracy" in metrics
    instance = metrics["Accuracy"]()
    assert instance.calculate(np.array([1, 1]), np.array([1, 0])) == 0.5


def test_unified_runner_is_importable(tmp_path):
    from lono_libs import UnifiedRunner

    runner = UnifiedRunner(
        output_base_dir=str(tmp_path), enable_logging=False, enable_visualizations=False
    )
    assert runner._output_base_dir == str(tmp_path)


def test_legacy_evaluator():
    import pandas as pd

    from lono_libs import Evaluator
    from lono_libs.classification import Accuracy

    evaluator = Evaluator([Accuracy()])
    results = evaluator.evaluate_models(
        [
            {
                "model_name": "demo",
                "model_type": "Classification",
                "y_true": np.array([0, 1, 1]),
                "y_pred_train": np.array([0, 1, 1]),
                "y_pred_test": np.array([0, 1, 0]),
            }
        ]
    )
    frame, best = results
    assert isinstance(frame, pd.DataFrame)
    assert frame.loc[0, "Testing Score"] == pytest.approx(2 / 3)
    assert "Accuracy" in best


def test_roc_auc_alias_points_to_rocauc():
    import lono_libs as lono

    assert lono.ROC_AUC is lono.ROCAUC
