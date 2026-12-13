Migrating from 1.x to 2.x
=========================

Version 2 keeps the 1.x class names working but moves every score behind one
registry. This page lists what changed, what still works, and how to move a
script that used the notebook-era API. Every name below is registered in
``lono_libs`` 2.2.0 and can be checked with ``lono info <name>``.

The short version
-----------------

1.x code that calls a class directly keeps running:

.. code-block:: python

   from lono_libs import Accuracy
   Accuracy().calculate([0, 0, 1, 1], [0, 1, 1, 1])

New code should call the registered function, which checks its inputs once and
documents its formula:

.. code-block:: python

   import lono_libs as lono
   lono.accuracy([0, 0, 1, 1], [0, 1, 1, 1])
   lono.get_spec("accuracy").formula

Class to function
-----------------

``Accuracy``
    ``accuracy`` (labels)

``BalancedAccuracy``
    ``balanced_accuracy`` (labels)

``CohensKappa``
    ``cohens_kappa`` (labels)

``F1Score``
    ``f1_score`` (labels)

``Precision``
    ``precision`` (labels)

``Recall``
    ``recall`` (labels)

``MatthewsCorrelationCoefficient``
    ``matthews_corrcoef`` (labels)

``LogLoss``
    ``log_loss`` (proba)

``ROCAUC``
    ``roc_auc`` (scores)

``MAE``
    ``mae`` (continuous)

``MSE``
    ``mse`` (continuous)

``R2Score``
    ``r2_score`` (continuous)

``ConfusionMatrix`` has no registry twin: a matrix is not a scalar, so the class
remains the only form. ``get_all_metrics()`` still returns the class mapping
that ``UnifiedRunner`` expects.

Behaviour changes you can observe
---------------------------------

- **No rounding.** Regression metrics return full precision; 1.x rounded many of
  them to four decimals. A test that compared to ``round(value, 4)`` needs
  ``pytest.approx`` or an explicit ``round``.
- **``CohensKappa`` returns -1 for complete disagreement.** 1.x clamped the
  value to 0, which hid the difference between "no agreement" and "worse than
  chance".
- **Inputs are checked once, before the metric runs.** Empty arrays, mismatched
  shapes and NaN raise ``ValueError`` naming the metric. 1.x compared two arrays
  of different length row by row and returned a plausible number.
- **``Evaluator`` uses probabilities only where the metric declares**
  ``kind="proba"`` rather than guessing from the model type.
- **Importing a module no longer runs a demo pipeline.** The 1.x scripts that
  ran on import are in ``examples/legacy/`` and are meant to be run, not
  imported.

Finding things
--------------

.. code-block:: python

   lono.list_metrics("probability")        # 100 names
   lono.search_metrics("kappa")            # names, formulas, tags and notes
   lono.get_spec("roc_auc").higher_is_better
   lono.metric_info("roc_auc")             # alias kept for 1.x code

From a shell, ``lono list``, ``lono search kappa``, ``lono info roc_auc``,
``lono demo`` and ``lono docs docs/metrics-reference.md`` cover the same ground.

If a name moved
---------------

``UnknownMetricError`` means the catalog does not contain that name in this
version. Search first; the error message points at ``list_metrics()``. Names are
lowercase and underscore-separated, and the deprecated class spelling is not a
registered metric name.
