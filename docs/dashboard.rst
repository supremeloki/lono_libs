LONO interactive dashboard
==========================

The dashboard is a standalone, responsive catalog explorer backed by the live metric registry.

.. note::

   Build the catalog data first with ``python docs/export_dashboard_data.py``.

Open the `interactive dashboard <explorer.html>`_ in this documentation build.

The explorer supports metric search, family and input-kind filters, scoring-direction filters,
formula and metadata inspection, and CSV export. Its charts are calculated from the same
registry used by the Python API. If the exported data is unavailable, the explorer reports
that condition rather than substituting sample metrics.
