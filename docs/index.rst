Welcome to LONO's documentation!
================================

`lono_libs` is a metrics engine for machine learning. Version 2 ships **1,000
documented metrics in ten families** — classification, regression, ranking,
probability, statistics, agreement, distance, information, clustering and time
series — behind one searchable registry, plus a model benchmark that turns a
zoo of estimators into a ranked leaderboard.

The core library depends only on NumPy. scikit-learn, pandas, scipy and the
gradient-boosting libraries are optional extras used by the model zoo.

The complete, generated catalog — every metric name, input kind, direction and
formula — lives in the `metric reference
<https://github.com/supremeloki/lono_libs/blob/main/docs/metrics-reference.md>`_.

.. code-block:: python

   import lono_libs as lono

   lono.list_metrics("probability")[:5]
   lono.accuracy([0, 0, 1, 1], [0, 1, 1, 1])
   lono.search_metrics("kappa")

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   dashboard
   quickstart_usage
   migration
   api
   metrics
   examples

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
