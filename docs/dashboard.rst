LONO dashboards
===============

Two standalone pages ship with the documentation. Both are plain HTML with no
build step at read time, and both report a real run of the library rather than
sample data.

Model selection
---------------

The `model-selection dashboard <model-dashboard.html>`_ renders the notebook's
own decision: twelve regressors scored on the seven reference metrics, the best
algorithm in every column, and the six weighting schemes of the
``All Combination`` section.

``docs/build_model_dashboard.py`` re-runs the pipeline (1,000 samples, five
features, degree-2 polynomial features, an 80 / 20 split) and embeds the scored
matrix in the page. In the browser you can:

- click a metric column to sort the algorithms by it;
- pick one of the six schemes, which re-weights and re-ranks the field;
- move the weight sliders to build a custom scheme and watch the ranking change;
- select an algorithm to compare its raw value and normalised score per metric;
- download the embedded data as JSON.

Because the maths runs in the page, no server is involved: the same file works
from ``file://``, from GitHub Pages and from a Sphinx build.

Metric registry
---------------

The `registry explorer <explorer.html>`_ is the catalog view: search 1,000
metrics, filter by family and input kind, inspect contracts and export CSV. Its
data comes from the live registry through ``docs/export_dashboard_data.py``.
If the exported payload is unavailable, the explorer reports that condition
instead of substituting sample metrics.
