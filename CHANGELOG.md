# Changelog

All notable changes to `lono_libs` are documented here.  The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.1.0] - 2026-12-02

Closes the two gaps found when the 1,000-metric catalog was compared, section by
section, with the source notebook.

### Added

- **`lono_libs.optimizer.MetricsOptimizer`** - the notebook's composite scorer
  as a library class: the same seven reference values, the same per-family
  normalisation (`1 / (1 + value / reference)` for `MAE`/`MSE`, distance from
  reference for `Kurtosis`/`Skewness`, ratio elsewhere), the six weighting
  schemes, `Mean_Score`/`Best_Score`, `rank()`, spider plots with a reference
  ring, `print_results` and `print_best_metrics`.

### Fixed

- **`MatthewsCorrelationCoefficient` for more than two classes.** The class used
  to average the one-vs-rest MCC of each class; it now uses the general
  confusion-matrix formula (the one scikit-learn and the registry version
  already used). On 300 random multiclass samples the two disagreed every time,
  by up to 0.052.

## [2.0.0] - 2026-12-02

The 2.x line rebuilds LONO from a notebook into a library with a stable,
documented catalog.  The 1.x class API keeps working, but every code path is now
backed by a single registry.

### Added

- **1,000 registered metrics across ten families** — classification,
  regression, ranking, probability, statistics, agreement, distance,
  information, clustering and time series, exactly 100 each.
- **`MetricSpec` registry** (`lono_libs.registry`) with unique names,
  documented formulas, input kinds, direction flags, search, snapshots and a
  hard `assert_catalog()` contract that fails on import if a family is not
  exactly 100 metrics.
- **Declared input kinds** (`InputKind`) so a metric states whether it consumes
  labels, scores, probabilities, vectors, ratings, distributions, time series,
  cluster assignments or feature matrices.
- **Registry-driven evaluation** (`lono_libs.evaluation`): `evaluate`,
  `compare`, `Evaluator`, task detection and curated default metric sets.
- **`ModelBenchmark`** — fits a model zoo, scores every model on every metric,
  normalises each metric to 0–100 in the correct direction, ranks the models and
  exports Markdown, JSON and DataFrame leaderboards.  Failing models are
  reported instead of aborting the run.
- **Command line interface** — `lono list|search|info|demo|docs`, also
  available as `python -m lono_libs`.
- **Generated metric reference** (`docs/metrics-reference.md`) produced from the
  catalog, plus a `lono docs` command to regenerate it.
- **Examples** under `examples/`, including the 1.x scripts moved to
  `examples/legacy/`.
- **Test suite** covering the catalog contract, all 1,000 metrics with
  kind-aware fixtures, agreement with scikit-learn/scipy, the evaluator, the
  benchmark, the CLI, the model zoo and 1.x compatibility.
- **CI** on Python 3.9–3.13, packaging smoke test, `Dockerfile` and `Makefile`.

### Changed

- **Adopted the `src/` layout** so tests exercise the installed package, not the
  working directory.
- **Core dependencies reduced to NumPy.** scikit-learn, pandas, scipy,
  matplotlib, xgboost, lightgbm and catboost are optional extras; importing
  `lono_libs` no longer requires them.
- **Importing a metric module no longer executes a demo pipeline.** The 1.x
  scripts that ran on import live in `examples/legacy/` and are documented as
  scripts.
- **`get_all_metrics()`** is now a lazy mapping over the compatibility classes,
  so the registry is the single source of truth for names and formulas.
- **Regression metrics** no longer round their result to four decimals;
  values are returned at full precision.
- **`Evaluator`** selects probability-based scoring only for metrics that
  require it, instead of guessing from the model type.

### Fixed

- Binary metrics (`balanced_accuracy`, `precision`, `recall`, `f1_score`) accept
  probability matrices through `calculate_from_proba` and take the argmax, as
  the 1.x tests and documentation promised.
- `CohensKappa` returns `-1` for complete disagreement instead of clamping to
  `0`; empty input returns `0`.
- `ConfusionMatrix` returns an empty array for empty input and a full
  `(k, k)` table otherwise.
- `LogLoss` and `ROCAUC` agree with scikit-learn for binary and multiclass
  inputs, including multiclass OvR macro averaging.
- `MatthewsCorrelationCoefficient` matches `sklearn.metrics.matthews_corrcoef`.
- `np.trapz` (removed in NumPy 2) replaced with `np.trapezoid`.
- `ModelBenchmark` no longer feeds labels to probability metrics or
  probabilities to label metrics.
- `models.create_model_instance` only passes constructor arguments the estimator
  actually accepts, so the optional boosters stay optional.

### Removed

- Import-time demo execution in `lono_libs/classification/` and
  `lono_libs/regression/`.
- Hard runtime dependencies on xgboost, lightgbm and catboost.

## [1.0.0] — 2025-10-17

### Added

- First stable release: `UnifiedRunner`, `Evaluator`, ten classification
  metrics, six regression metrics, weighted scoring, reporting and
  visualisations.
- Support for scikit-learn, XGBoost, LightGBM and CatBoost models.
- Sphinx documentation, examples and a pytest suite.

[2.0.0]: https://github.com/supremeloki/lono_libs/compare/v1.0.0...v2.0.0
