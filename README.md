# LONO — the metrics engine for machine learning

[![CI](https://github.com/supremeloki/lono_libs/actions/workflows/ci.yml/badge.svg)](https://github.com/supremeloki/lono_libs/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Metrics](https://img.shields.io/badge/metrics-1000-43e3a3.svg)](docs/metrics-reference.md)

<p align="center">
  <a href="https://supremeloki.github.io/lono_libs/arena/"><img src="docs/dashboard.png" width="1160" alt="The LONO arena: one thousand configurations on one table, the notebook's twenty metrics side by side, the winner chosen by distance to the target"></a>
</p>

**[Open the arena](https://supremeloki.github.io/lono_libs/arena/)** — one thousand
fitted configurations on one table, scored on twenty columns: the notebook's
sixteen
metric sections plus four the page adds (RMSE, MedAE, explained variance,
specificity). Every column keeps the notebook's own rule: the winner is the model
closest to the target, never the largest number. The `All Combination` weights
are reproduced in the *leaders* tab. The
[metric registry](https://supremeloki.github.io/lono_libs/registry.html) lives
beside it.

LONO started as a notebook that compared about thirty estimators over seventeen
metrics and picked the model closest to a target. Version 2 turns that idea into
a library you can depend on: **one thousand documented metrics in ten families**,
a searchable registry, a model benchmark with a leaderboard, a command line
interface and a compatibility layer for the original class-based API.

The arena is not a mock-up. `docs/arena/precompute.py` fits 500 regression and
500 classification configurations on the notebook's own table and writes the
twenty scores of every slot to `docs/arena/runs/`. The React page reads those
files: each column re-sorts by `|test − target|`, the synthesis tab ranks all
1,000 slots, and the catalogue tab states, for all 1,000 named algorithms of the
source list across its nineteen categories, which ones are scored in the run,
which have code but no slot, and why the rest cannot be fitted on one numeric
table. On that table 71 names
are scored, 3 have an implementation but no slot, and 926 say what they would
need — text, images, edges, a sequence, an environment. Fourteen of the nineteen
categories have no scored member at all: "1,000" here is a catalogue of names and
74 is the number of implementations, and the page prints both rather than letting
the first stand for the second. `tests/arena/` asserts those counts.

The published page is static, so the pipeline travels with it:
`ui/src/browser.js` parses the CSV, reproduces the notebook's split, standardise
and degree-2 expansion, and fits a smaller zoo (eight regressors or six
classifiers) with the same twenty columns. `ui/src/spec.js` is generated from
`engine.py`, and `tests/arena/test_spec_parity.py` plus `npm run test:engine`
fail if the browser drifts from the Python. The thousand-slot zoo still needs
`python docs/arena/server.py`; the static page says how many models it fits
rather than pretending it can run all of them.

The core has **no dependency beyond NumPy**. scikit-learn, pandas, scipy and the
gradient-boosting libraries are optional and only needed for the model zoo.

## Why LONO

- **One vocabulary.** `accuracy`, `mae`, `ndcg_at_10`, `silhouette_score`,
  `transfer_entropy_lag1` — every metric takes `(y_true, y_pred)` and returns a
  plain `float`.
- **Ten families, one hundred each.** Classification, regression, ranking,
  probability, statistics, agreement, distance, information, clustering and
  time series.
- **Discovery built in.** Search by name or formula, inspect the exact input
  shape a metric expects, and generate a Markdown reference from the catalog.
- **Benchmarks that explain themselves.** `ModelBenchmark` fits a model zoo,
  normalises every metric to 0–100 in the right direction, and ranks models by
  the mean normalised score.
- **No silent drift.** The suite executes all 1,000 metrics with fixtures that
  match their declared input kind, and checks **all 1,000** of them against
  formulas reimplemented from scikit-learn, scipy and NumPy alone to a relative
  tolerance of 1e-7 (`tests/_references.py`, `tests/test_reference_values.py`).
  That count is asserted in the suite, so a metric cannot lose its reference
  quietly. The references have found real errors, each fixed and listed in the
  changelog: wrong signs in
  `information_gain`, `nll_beta` and `nll_negative_binomial`, a `cronbach_alpha`
  that divided by zero and read 0 for every input, a Krippendorff coincidence
  matrix that dropped every agreeing pair, an AC2 that used disagreement weights
  as agreement, multi-rater coefficients that ignored raters, and an
  `uncertainty_coefficient` that conditioned on the wrong variable, a
  `damerau_levenshtein_distance` that charged two edits for one transposition,
  and three label-ranking metrics that mishandled tied scores.  Every family
  now has a reference for all 100 of its metrics, and
  `tests/test_properties.py` adds 113 metamorphic checks (symmetry, triangle
  inequality, range, row-order and relabelling invariance, perfect agreement
  scoring exactly one) that a single hand-picked fixture cannot catch.
  `tests/test_metamorphic_laws.py` adds 178 more: the unit laws of every
  distance, the ties between a statistic and its definition (RMSE against MSE,
  population variance against sample variance, Spearman against Pearson on
  ranks, F1 against the harmonic mean, ROC AUC against Youden J), the
  information identities, cutoff monotonicity in ranking, and the paired-error
  laws of the time-series family.
- **Names that are the same function, said out loud.** Some names in the
  catalog are not independent measurements. On binary relevance, the only
  relevance the `ranking` family accepts, the ERR discount factor is one, so
  `err_at_k` reduces to the reciprocal rank of the first relevant item and
  equals `mrr_at_k` at every k - 0.3333 for both at five on the fixture. The
  three adjusted mutual information names return one value on the
  classification fixtures (0.3461 for all three on the clustering one), being
  three published spellings of the same adjustment, though they separate on
  some inputs the family accepts. Read them as spellings, not as evidence.

## Installation

```bash
git clone https://github.com/supremeloki/lono_libs.git
cd lono_libs

# Core library (NumPy only)
pip install -e .

# Core + scikit-learn model zoo used by ModelBenchmark
pip install -e ".[models]"

# Everything, including optional boosters
pip install -e ".[all]"
```

## Quick start

```python
import lono_libs as lono

y_true = [0, 0, 1, 1, 1, 0, 1, 0]
y_pred = [0, 1, 0, 1, 1, 0, 0, 0]

lono.accuracy(y_true, y_pred)  # 0.625
lono.f1_macro(y_true, y_pred)  # 0.619...
lono.cohens_kappa(y_true, y_pred)  # 0.25
```

Discover metrics without reading the source:

```python
lono.list_metrics("probability")[:5]
lono.search_metrics("kappa")
spec = lono.get_spec("roc_auc")
spec.kind  # 'scores'
spec.higher_is_better
spec.formula
```

Evaluate a prediction pair with a task-aware default set:

```python
from lono_libs import evaluate

evaluate(y_true, y_pred)  # {'accuracy': 0.625, 'f1_macro': 0.619..., ...}
```

Or ask for specific metrics and full metadata:

```python
from lono_libs import compare

for result in compare(y_true, y_pred, metrics=["accuracy", "cohens_kappa"]):
    print(result.name, result.value, result.higher_is_better)
```

## Benchmark a model zoo

```python
from lono_libs.evaluation import ModelBenchmark

board = ModelBenchmark(task="classification", random_state=42).run(X, y)

print(board.to_markdown())
board.best().model, board.best().score
board.to_json("leaderboard.json")
```

Every model receives a 0-100 score per metric (min-max within the run, reversed
for metrics where lower is better) and a composite score equal to the mean of
those values. A model that cannot be fitted is reported as an error instead of
aborting the run.

## Composite scoring (the notebook's `MetricsOptimizer`)

The seven headline metrics can be folded into a single weighted score with the
same rules as the original notebook: fixed reference values (`Accuracy` 0.98,
`MAE` 0.01, `Kurtosis` 3.0, ...), one normalisation per metric family, and six
weighting schemes.

```python
from lono_libs import MetricsOptimizer

opt = MetricsOptimizer()
opt.evaluate_model(y_test, model.predict(X_test), "ridge")
opt.evaluate_model(y_test, baseline.predict(X_test), "baseline")

opt.print_results()  # metric table, every scheme, top three
opt.print_best_metrics()  # best model per metric, per scheme, overall
opt.plot_top_models(3)  # spider plots with a reference ring
```

`MAE` and `MSE` are normalised as `1 / (1 + value / reference)`, `Kurtosis` and
`Skewness` by distance from their reference, everything else as
`value / reference`. Pass `legacy_accuracy=False` to score discrete
predictions by exact agreement instead of the notebook's Pearson correlation.

## Command line

```bash
lono list                        # 1000 metrics in 10 categories
lono list distance               # one family
lono search kappa                # name/formula search
lono info roc_auc                # input kind, direction and formula
lono demo --samples 500          # benchmark scikit-learn models
lono docs docs/metrics-reference.md
```

`python -m lono_libs ...` works exactly like the `lono` entry point.

## The ten families

| Family | Examples | Count |
|---|---|---|
| Classification | accuracy, f1_macro, matthews_corrcoef, hamming_loss | 100 |
| Regression | mae, rmse, r2_score, mape, smape | 100 |
| Ranking | ndcg_at_10, mrr_at_10, precision_at_10, average_precision | 100 |
| Probability | log_loss, brier_score, ece_10, crps_normal | 100 |
| Statistics | pearson_correlation, spearman_correlation, kurtosis | 100 |
| Agreement | cohen_kappa_raters, fleiss_kappa, icc_2_k_absolute | 100 |
| Distance | euclidean_distance, cosine_distance, levenshtein_distance | 100 |
| Information | mutual_information, kl_divergence, transfer_entropy_lag1 | 100 |
| Clustering | silhouette_score, adjusted_rand_index, davies_bouldin_score | 100 |
| Time series | ts_mae, ts_mase, ts_theil_u2, ts_dtw_distance | 100 |

The generated [metric reference](docs/metrics-reference.md) lists every name,
input kind, direction and formula. Each family also has a runnable end-to-end
example in `examples/families/`, one file per family:

```bash
python examples/families/classification.py
python examples/families/ranking.py
```

Each script prints a small table computed from the registry at run time, and
`tests/test_example_families.py` recomputes every printed value, so an example
cannot drift away from the library.
 [docs/performance.md](docs/performance.md) is
the measured cost of the same thousand metrics (`bench/bench_metrics.py`) -
median 41 µs, 95th percentile 411 µs, whole sweep 120 ms on the machine it names.

## Input kinds

Each metric declares the shape it needs, so the library can validate usage and
the test-suite can build the right fixture:

`labels`, `multilabel`, `scores`, `proba`, `continuous`, `series`, `vectors`,
`strings`, `discrete`, `ratings`, `features_labels`, `clusters`,
`distribution_*`, `intervals` and `samples`.

See `lono_libs.INPUT_KINDS` and `get_spec(name).kind`.

## Versioning and deprecation

The version is `MAJOR.MINOR.PATCH`:

- **PATCH** — a fix that leaves every published value unchanged.
- **MINOR** — new metrics, new input kinds, new optional parameters.
- **MAJOR** — a renamed or removed public name, or a changed value for a name
  that already existed.

A *public name* is a metric reachable through `lono_libs.get_metric`, a name in
the registry, an input kind, or a class exported from a `lono_libs.<family>`
module. Removing or renaming one follows a fixed order:

1. The name keeps working and emits `DeprecationWarning` naming its replacement.
2. Its docstring and the reference table carry `.. deprecated::` with the
   version that added the warning.
3. It is removed no earlier than the second minor release after that — at least
   six months — and only in a major release.

A correction that changes a number is treated as breaking, not as a fix: the
entry in `CHANGELOG.md` states the old and the new value, the way this release
does for the twelve set coefficients that used to return zero for every input.
Silently changing a published number is the one thing this policy forbids.

## Backward compatibility

The 1.x API still works:

```python
from lono_libs.classification import Accuracy, ROCAUC
from lono_libs.regression import MAE, R2Score
from lono_libs import UnifiedRunner, Evaluator

Accuracy().calculate(y_true, y_pred)
UnifiedRunner(enable_visualizations=False)
```

The old demo scripts moved to `examples/legacy/`; importing a metric module no
longer executes a pipeline as a side effect.

## Development

```bash
pip install -e ".[dev]"
python -m pytest
ruff check .
python -m build
```

- `tests/test_catalog.py` — the 10×100 catalog contract.
- `tests/test_contract.py` — executes every metric against its declared kind.
- `tests/test_golden.py` — agreement with scikit-learn and scipy.
- `tests/test_benchmark.py` — leaderboard, scoring and exports.
- `tests/test_cli.py` — every CLI command.

## Project layout

```
src/lono_libs/
├── registry.py          # registration, search, catalog contract
├── types.py             # MetricSpec, MetricResult, categories, input kinds
├── metrics/             # the ten families (100 metrics each)
├── evaluation/          # registry evaluator, ModelBenchmark, reports
├── cli.py               # `lono` command
├── classification/      # 1.x class-based API (compatibility)
├── regression/          # 1.x class-based API (compatibility)
└── core/                # 1.x IMetric/Evaluator/ScoreAggregator

tests/                   # catalog, contract, golden, benchmark, CLI, legacy
examples/                # runnable examples, 1.x scripts in examples/legacy/
docs/                    # Sphinx sources and the generated metric reference
```

The package uses the standard `src/` layout, so tests and examples always
import the installed distribution rather than the working tree.

## License

MIT — see [LICENSE](LICENSE).
