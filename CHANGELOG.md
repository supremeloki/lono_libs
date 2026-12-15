# Changelog

All notable changes to `lono_libs` are documented here.  The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **`docs/migration.rst`** - the 1.x to 2.x guide that was missing: the class to
  function table with each function's input kind, the observable behaviour
  changes (no rounding, kappa at complete disagreement, input checks,
  `Evaluator` probabilities, no import-time demos) and how to find a renamed
  metric. `tests/test_migration_doc.py` reads the guide and fails if a row names
  a metric the registry does not have with the declared kind, or if a 1.x class
  was dropped. It caught `matthews_correlation_coefficient` (the real name is
  `matthews_corrcoef`) while the page was being written.
- **Alias notes on the metrics that share a function.** `err_at_1`, `err_at_3`,
  `err_at_5`, `err_at_10` and `err_at_20` now say in their own metadata that
  binary relevance reduces them to `mrr_at_k`, and the two adjusted mutual
  information names say they are one implementation. Before this,
  `MetricSpec.notes` was empty for all 1,000 metrics: the field existed, the CLI
  printed it and search indexed it, but nothing ever filled it. Seven metrics
  carry notes today; the other 993 are not aliases, and a note saying "none" on
  each of them would be noise in the search index.
- **`tests/test_helpers.py`** - 63 edge cases of the shared numeric helpers:
  shape and emptiness errors, NaN reporting, sample weights, every supported
  statistic and average, degenerate correlations and divergences, and the
  ranking cutoffs.
- **`tests/test_api_surface.py`** - the scoring aggregator's zero weight,
  negative lower-is-better score and relative improvement; the abstract
  `IMetric` base class; every `validate_spec` rejection; the report helpers; and
  `python -m lono_libs`.
- **`tests/test_legacy_classification_branches.py`** - the `binary`, `micro` and
  `macro` averaging modes of the 1.x classes, the probability entry points, the
  multiclass log loss and ROC paths and their degenerate cases.
- **`tests/test_cli.py`** - the `demo` command on both tasks with and without a
  JSON export, `info --json`, `--version`, the category-restricted search and a
  metric that has notes.
- **`tests/test_agreement_matrices.py`** (401 tests) - the ratings family driven
  with real multi-rater tables instead of only the two-column fixture the
  reference suite uses: three- and four-rater matrices for all 98 `ratings`
  metrics, the mean/max/min/std of the pairwise kappas asserted against the
  kappas they average, two-column tables asserted to equal the flat-vector
  answer, Fleiss on four raters asserted lower than on its first two, the weight
  schemes asserted to disagree, and a one-rater table asserted to be rejected by
  name.
- **`tests/test_benchmark.py`** - `ModelScore.as_dict`, `Leaderboard.top`/`best`,
  the empty board's markdown, `evaluate_predictions`, `ignore_errors=False`
  re-raising the model failure, an all-failing run, and the three-class
  `predict_proba` path that keeps the probability matrix.

### Fixed

- **`mcdonald_omega` no longer leaks a NumPy `RuntimeWarning`.** A constant item
  was handled by substituting `1.0` for its zero standard deviation, which still
  let `np.corrcoef` divide by zero; the NaN was then discarded by `nan_to_num`.
  The caller saw `0.0` plus "invalid value encountered in divide" pointing inside
  NumPy. The degenerate item is now detected before the correlation and `0.0`
  is returned without a warning (the documented degenerate value).
- **A one-rater agreement table now fails with a message, not an `IndexError`.**
  Twenty-one of the 98 `ratings` metrics index `mat[:, 1]` directly, so a
  `(n, 1)` table reached NumPy and raised "index 1 is out of bounds", or leaked
  "mean of empty slice" from a variance. `check_metric_inputs` rejects the shape
  before the metric runs and names the metric and the argument.

### Removed

- **`ModelBenchmark._metrics_accept_proba`** - a private helper that nothing
  called (the per-metric `kind` lookup inside `_compute` replaced it). Dead code
  with no test is a liability, not an API.

### Changed

- **`pandas` moved into the base install.** `pip install lono_libs` used to
  install numpy alone, while eight of the 38 names the package exports
  (`Evaluator`, `UnifiedRunner`, `ReportingGenerator`, `ScoreAggregator`,
  `BestResultFinder`, `IMetric`, and the two report generators) imported pandas
  at module level. The first line of the README raised `ModuleNotFoundError`.
  pandas is now a base dependency; `scikit-learn` and `matplotlib` stay in the
  `models` extra, and a lazy name that still needs one of them raises
  `ImportError: <name> needs 'matplotlib', which the base install does not
  carry. Install it with pip install lono_libs[models]` instead of a bare
  traceback.
- **Coverage gate raised by measurement, not by configuration.** The suite now
  covers 92.46% of `src/lono_libs` (branches included) against 88.4% before,
  across 4,218 tests; the remaining uncovered lines are defensive branches
  (`total == 0` after an empty input has already been rejected), the internal
  `k < 2` guards the input validator now runs ahead of, and 1.x duplicate paths.

## [2.2.0] - 2026-12-10

The release that makes the thousand metrics agree on what a bad input is, checks
all 1,000 of them against formulas written from somewhere else, and stops
guessing at what a metric costs.

### Added

- **`docs/performance.md` and `bench/bench_metrics.py`** - every metric is timed
  on its own fixture: 120 ms for the whole catalog, 41 µs median, 4798 µs for
  the slowest (`ts_dtw_distance`). The page names the interpreter, NumPy version
  and repeat count it was measured with, and `tests/test_performance_doc.py`
  keeps it covering the catalog.
- **`.github/workflows/publish.yml`** - on a `v*` tag it builds, refuses a tag
  that does not match `pyproject.toml`, runs `twine check`, and uploads to PyPI
  through trusted publishing, so no token is stored in the repository.
- **`tests/test_properties.py`** - 113 metamorphic checks over the catalog:
  distance symmetry and the triangle inequality, bounded scores inside [0, 1],
  invariance to row order, row duplication, label renaming and rater order, and
  perfect agreement scoring exactly one. A single fixture value cannot catch a
  metric that is symmetric in theory and not in code.
- **57 more independent references, all of `statistics`.** Every descriptive,
  association and effect-size measure now has a formula written from its
  definition: pair counting for Kendall tau-a, Goodman-Kruskal gamma and Somers
  D, the double-centred distance correlation, the SAS form of Hoeffding D,
  Chatterjee's xi from the rank sequence, Lin's concordance from its two
  variances, partial and semi-partial correlation from residualised trends, and
  the ANOVA effect sizes from their sums of squares. `statistics` joins
  `classification`, `regression`, `agreement` and `information` at 100 of 100
  checked, and the floor asserted by `tests/test_reference_values.py` moves from
  745 to 809.
- **32 more references, all of `probability`.** The Brier decomposition is
  rebuilt from equal-width bins, the logistic recalibration pair is fitted by an
  independent optimiser, and the proper scoring rules, calibration z, Hosmer-
  Lemeshow, interval score and both unit-scale CRPS forms are written from their
  definitions. The three distribution likelihoods use SciPy's log densities, so
  the Wald density is now checked against `scipy.stats.invgauss` rather than
  against the same algebra twice. The asserted floor is 841.
- **15 numeric distance references.** Bhattacharyya, fidelity and Matusita
  from the Bhattacharyya coefficient, Hassanat and Motyka from the histogram
  overlap, Renyi-2 by its log-sum formula, Clark and the two standardised
  forms from their vectors, energy distance from the three pairwise means,
  Kendall as the discordant-pair fraction, and mutual information from a
  joint table counted here rather than in the library. The asserted floor is
  855.
- **54 more references, all of `clustering`.** The internal indices are
  recomputed from the point matrix - centroids, both sums of squares, the
  full pairwise distance matrix, the radii, the ten-point distance spread -
  and the external ones from the contingency table: pair counts for
  Jaccard and Dice, purity, greedy matching accuracy, pair precision,
  recall and F1 of the matched labelling, cluster lambda, the contingency
  chi-square, Cramer's V and the chance-adjusted mutual information with
  the Vinh expectation. `clustering` joins the families at 100 of 100
  checked and the floor is 909.
- **64 more references, all of `timeseries`.** Accuracy ratios from their
  own denominators, Ljung-Box from the residual autocorrelations, the runs
  test from its expected count and variance, DTW from the dynamic programme,
  the Hurst exponent from the rescaled range, and the spectral terms from the
  periodogram. The normal band gives the coverage, sharpness, Winkler and
  interval score, and the pinball losses use the same quantile forecast.
  `timeseries` joins the families at 100 of 100 checked and the floor is 973.
- **The last 27 references, which close the catalog.** The 23 string
  distances are written as full dynamic-programming tables (Levenshtein,
  unrestricted Damerau, LCS, longest common substring, Needleman-Wunsch,
  Smith-Waterman), the Jaro match window, the gram and token set measures
  and the census Soundex rule; `harmonic_euclidean` is the harmonic-weighted
  sum of squared differences. `coverage_error`,
  `label_ranking_average_precision` and `label_ranking_loss` are compared
  with scikit-learn. All 1,000 metrics now carry a checked reference and the
  asserted floor is 1,000.
- **Fixtures that no longer saturate their family.** The ranking fixture put
  every positive above every negative, so precision, recall, MRR, ERR and
  NDCG at every cutoff returned exactly 1.0 and agreed with their references
  for that reason alone. The scores are now weak enough that the first item
  is not relevant, so each cutoff returns a value between 0 and 1. The
  multilabel fixture grew from five labels to twelve in
  `tests/test_reference_wide.py`, where every multilabel reference is run a
  second time over the same truth. Both changes touch the fixtures only; all
  1,000 references still agree.
- **`examples/families/`: one end-to-end example per family.** Each of the ten
  files builds its own small input for the kind that family reads, calls three
  metrics through the registry and prints a table with the direction each
  metric declares. The numbers are computed at run time, and
  `tests/test_example_families.py` loads every file, calls `main()` and
  recomputes each value from the example's own `INPUTS`, so an example cannot
  print a stale figure.
- **`tests/test_metamorphic_laws.py`: 72 laws over ten families.** A second
  layer after `tests/test_properties.py`, aimed at the unit laws and the
  cross-metric ties that a swapped argument breaks while every pinned
  reference stays green: the remaining 37 symmetric distances vanish on
  identical vectors, the norms are one-homogeneous and translation invariant,
  and the statistics have to agree with their own definitions (RMSE = sqrt(MSE),
  population variance = sample variance x (n-1)/n, Spearman = Pearson on ranks,
  a wide-delta Huber loss = half the MSE, the median pinball loss = half the
  MAE, F1 = the harmonic mean of precision and recall, ROC AUC = (J + 1) / 2,
  PABAK = 2 x observed agreement - 1). The information section repeats the
  identities that caught the uncertainty coefficient: MI = H - H(X|Y),
  H(X,Y) = H(X) + H(Y|X), nats = bits x ln 2. The ranking and time-series
  sections pin cutoff monotonicity and error homogeneity. 178 checks in all.
- **`tests/arena/test_catalog_shape.py`** - the arena catalogue is pinned as data:
  1,000 entries, nineteen categories, the per-category counts, a reason for every
  family that has no tabular member, and a state on every entry. The docstring had
  claimed "twenty categories" for months and no test noticed, so the shape is now
  an assertion rather than a comment.

### Changed

- **Input contract for every metric.** A metric compares two things row by row,
  so both arguments must describe the same observations. Only the families that
  called `check_pair` enforced that; `agreement`, `clustering`, `information`
  and two `probability` metrics returned a plausible number when the caller's
  arrays disagreed in length - 276 of the 1000. The check now runs once per
  public call, in the registry wrapper, and also rejects empty arrays and NaN or
  infinity, with a message that names the metric, both shapes and the fix.
  Behaviour change: code that relied on silent truncation now gets a
  `ValueError`.
- `docs/metrics-reference.md` is compared with a fresh `lono docs` generation by
  the test suite. It had drifted to "LONO 2.0.0 ships 1000 metrics" a release
  after the version moved on.
- **`mypy` now refuses an untyped def.** The 50 helpers that still had no
  signature were annotated (`Iterator[...]`, `Callable[..., float]`,
  `Tuple[...]`); `disallow_untyped_defs` and `disallow_incomplete_defs` are on,
  so 971 of 971 functions carry a full signature and CI fails on a new one. The
  package metadata author is the project identity
  (`S. Mohammad Masoumi <mk18.dev@gmail.com>`) instead of an address that
  belonged to nobody in the repository.

### Fixed

- **The arena catalogue's docstring counted the wrong number of categories.**
  `catalog.py` said a thousand algorithms in "twenty categories" while
  `catalog.json` has nineteen, and no test compared the two. The text now states
  the real shape (1,000 entries, 19 categories, 76 for the largest and 23 for the
  smallest) and the new shape test fails if either number drifts. No data changed.
- **`damerau_levenshtein_distance` charged two edits for one transposition.**
  The matrix was initialised with `0..n` along the whole first row and column
  and `maxdist` in every interior cell, which overwrote the two cells the
  recurrence reads at `(1, 1)`. `("ba", "ab")` returned 2 instead of 1 and
  `("abc", "acb")` returned 2 instead of 1, so the one operation the name
  promises was never cheaper than two substitutions. The border now carries
  `maxdist` and only the first interior row and column carry the index, as in
  the published algorithm; both cases return 1 and the fixture drops from 4
  to 3.
- **The three label-ranking metrics mishandled ties and empty rows.**
  `coverage_error` handed out distinct positions from `argsort`, where the
  definition gives every tied label the maximal rank of its group;
  `label_ranking_average_precision` did the same inside each row and dropped
  rows with no relevant label instead of scoring them 1;
  `label_ranking_loss` skipped those rows instead of counting them as zero.
  On the integer-scored fixture the values move from 3.06 to 3.40, from
  0.8200 to 0.7937 and from 0.2953 to 0.2717, all matching scikit-learn to
  1e-15.
- **`ts_partial_autocorrelation_lag2` was not location invariant.** The
  AR(2) regression behind it had no intercept column, so the estimate
  depended on the mean of the residuals: raising the actual series by 1000
  moved the value from 0.0613 to 0.5334. A partial autocorrelation is
  defined on demeaned data - lag 1 already went through `_acf`, which
  centres both halves - so the second lag now carries a constant and returns
  0.0568 on the fixture, matching `statsmodels.tsa.pacf(method="ols")` to
  1e-15.
- **`cluster_precision_greedy`, `cluster_recall_greedy` and
  `cluster_f1_greedy` returned the point accuracy.** The shared helper
  counted agreeing points and then set `fp` and `fn` both to the number of
  disagreements, so precision equalled recall by construction and F1 was
  the same number again - 0.75 on the fixture for all three. They now count
  pairs under the greedily matched labelling: 0.5567 precision, 0.6177
  recall, 0.5856 F1 for the same fixture.
- **`kl_symmetric_distance` returned the Jensen-Shannon divergence.** Its
  description says Jeffreys divergence, which is KL(p||q) + KL(q||p), but the
  code computed `0.5 KL(p||m) + 0.5 KL(q||m)` with m the midpoint histogram -
  that is Jensen-Shannon. On the fixture it returned 0.1109 where Jeffreys
  gives 1.4235 (base 2, matching `kl_divergence`). It now returns Jeffreys and
  the reference is written from the two directed KLs. Value change, recorded
  here with both numbers as the deprecation policy requires.
- **`nll_inverse_gaussian` was not a negative log likelihood.** The formula
  added the term that already belongs in the exponent, flipped the sign of
  `log(lam)` and carried `3 log(y)` with a minus. On the fixture it returned
  1.0797 where the Wald density gives 0.7952, so a poor fit could score better
  than a good one. It is now checked against `scipy.stats.invgauss` and agrees
  to 1e-7.
- **Twelve set coefficients returned zero for every input.** `_sets` turned the
  *values* of the two vectors into Python sets, so `[0, 1, 1, 0]` became `{0, 1}`
  on both sides and Jaccard, Dice, Overlap, Cosine, Tversky, Kulczynski,
  Mountford, Russell-Rao, Baroni-Urbani-Buser, Braun-Blanquet, Sokal-Sneath and
  Driver-Kroeber all compared `{0, 1}` with `{0, 1}`. A label pair is two subsets
  of the sample index; the 2x2 table now has a real `d` and every one of them
  returns its published value.
- **`russell_rao`, `sokal_sneath`, `driver_kroeber` and `baroni_urbani_buser`
  used formulas that were not the coefficients they are named after.** Russell-Rao
  divided by the union instead of `n`, Sokal-Sneath repeated Jaccard, Driver-Kroeber
  repeated Ochiai, and Baroni-Urbani-Buser multiplied the two set sizes where the
  definition has `sqrt(a*d)`. All four now follow the 2x2 definitions
  (Driver-Kroeber is Kulczynski II, which the literature states outright).
- **`jarque_bera_statistic` mixed two moment conventions.** It used the
  bias-corrected skewness next to the uncorrected excess kurtosis, which put
  the statistic 0.14% away from `scipy.stats.jarque_bera` on the same
  residuals. Both moments now use the method-of-moments form the test defines.
- **`uncertainty_coefficient` conditioned on the wrong variable.** The formula is
  `(H(Y) - H(Y | X)) / H(Y)`, but the code called `_conditional(b, a)`, which is
  `H(X | Y)`, and read 0.5144 where the mutual information over `H(Y)` is
  0.5119. The regression test now asserts that identity directly.
- Importing `lono_libs.classification.LogLoss` no longer overwrites the
  `LogLoss` class on the package, so `from lono_libs.classification import
  LogLoss` keeps returning the class after the submodule has been loaded.
- **`information_gain`** subtracted `H(prediction | label)` from the label
  entropy instead of `H(label | prediction)`, so on the same two vectors it
  disagreed with `mutual_information` (1.1796 against 1.1739) even though the
  two are the same quantity for discrete inputs. It now returns the mutual
  information, and `mean_lp_loss_p*` descriptions state the formula
  `(mean |y - yhat|^p)^(1/p)` instead of the ambiguous "mean L1.5 loss".
- **`cronbach_alpha` returned 0 for every input.** The call passed `0.0` as
  `safe_div`'s *denominator*, so the ratio was always `0/0`; the SEM, the error
  variance, the reliability index and all four separation indices inherited the
  zero.
- **Krippendorff's alpha dropped every agreeing pair.** The coincidence matrix
  skipped `i == j`, so raters who gave the same rating contributed nothing and
  perfect agreement scored 0. The matrix is now the textbook `n_c n_k / (m - 1)`
  with the diagonal included.
- **Gwet's AC2 used disagreement weights as agreement.** Perfect agreement
  scored -0.66. It now averages `1 - w` over rater pairs, which reduces to
  linearly weighted kappa.
- **Conger, Gwet AC1 and Randolph/Brennan used the wrong rater set.** Conger and
  AC1 averaged the pairwise coefficients instead of pooling the marginals, and
  Randolph read only the first two columns of a wider matrix, so a four-rater
  matrix disagreed with `pabak` on the same observed agreement.
- **KR-20 and KR-21 mixed variance conventions**, scoring 1.008 for a perfectly
  reliable four-item test, and they ran on 0-4 ratings where `p(1 - p)` is not a
  Bernoulli variance. They now use population variances and declare the new
  `binary_ratings` input kind.
- **`nll_beta` and `nll_negative_binomial` returned the log likelihood**, not
  its negative: the mean log density was added to the normalising constant with
  the wrong sign, so a sharper beta or negative-binomial forecast scored lower.
  Both now return a positive negative log likelihood, checked against
  `scipy.stats.beta.logpdf` and `scipy.stats.nbinom.logpmf`.
- **752 reference values** - `tests/_references.py` reimplements the metrics
  against NumPy, SciPy and scikit-learn only, and
  `tests/test_reference_values.py` asserts agreement to 1e-7. Previously 31 of
  the 1000 metrics had a number to check against; a wrong constant in the other
  969 passed the suite unnoticed. The newest tranche covers all 100 agreement
  coefficients - kappa, ICC, Cronbach, split-half, Krippendorff - which is where
  most of the errors above lived. The next tranche takes `information` from 16
  to 100 of 100, which is where `uncertainty_coefficient` turned out to subtract
  H(X | Y) from H(Y) instead of H(Y | X), and takes `classification` to 100 of
  100 by rebuilding every micro/macro/weighted average from a confusion table.
  The regression family follows, and `jarque_bera_statistic` turned out to mix
  a bias-corrected skewness with an uncorrected kurtosis.
- **Thirteen calibration errors declared the wrong direction.** `ece_5` through
  `ece_25`, `ace_5` through `ace_25` and `adaptive_ece_10` through
  `adaptive_ece_20` were registered as higher-is-better, while `mce_*` and
  `rms_calibration_error_*` in the same block correctly said lower - the whole
  point of an expected calibration error is that zero is perfect. No value
  changed; `SPEC` metadata and the direction column of
  `docs/metrics-reference.md` did, which matters to any sweep that ranks
  metrics by what it declares.
- **Two unit conventions the metamorphic laws now state instead of leaving
  implicit.** `brier_score` adds the per-class errors, so on two classes it is
  twice `brier_binary` while `brier_macro` equals it. `jensen_shannon_distance`
  is the square root of the divergence in nats, the same value
  `scipy.spatial.distance.jensenshannon` returns, while the unsuffixed
  `jensen_shannon_divergence` is in bits like every other logarithm in the
  catalog that carries no nats suffix; the `_nats` variant spells the
  conversion out.

## [2.1.0] - 2026-12-07

Arena release: the notebook's model-selection rule becomes a page you can open,
and the two numbers the notebook defines twice are now documented instead of
implied.

### Added

- **`docs/arena/`** - a thousand configured estimators (500 regression, 500
  classification) fitted on two bundled tables, twenty metrics per slot, and a
  React dashboard that re-sorts every column by `|test - target|`, ranks all
  1,000 slots, and reproduces the notebook's `All Combination` weighting schemes.
- **`docs/arena/build_site.py`** - assembles a static copy of the arena so a host
  without Python can serve the two saved runs read-only.
- **`schemeScores`** in `docs/arena/ui/src/lib.js` - the notebook's
  `normalize_metrics` transliterated, so the seven schemes name a winner in the
  browser.

### Fixed

- **Regression `Recall`** was computed on continuous predictions, so it came back
  as `None` for 470 of 490 rows and as a meaningless number for the other 18.
  It is now computed on the same median-binarised labels as `Precision`, `F1`,
  `Kappa`, `Bal. acc.` and `MCC`.
- **Stale run files** - every saved slot now matches the current zoo label
  (0 of 1,000 drifted, previously 415).
- **Seven duplicated font files** replaced by the two variable fonts they
  actually were; the static payload drops from 508 KB to 123 KB.

### Changed

- **Skewness is documented as the notebook's own ambiguity.** Section 6 computes
  `skew(y_true - y_pred)`, section 17 computes `skew(y_pred - y_true)`.
  `lono_libs.regression.Skewness` follows section 6, `skewness_residuals` and the
  arena follow section 17, and `tests/regression/test_skewness.py` now pins both
  and asserts they are exact negatives. The target is 0 either way, so neither
  ranking changes.

## [2.0.0] - 2026-12-02

The 2.x line rebuilds LONO from a notebook into a library with a stable,
documented catalog.  The 1.x class API keeps working, but every code path is now
backed by a single registry.

### Added

- **`lono_libs.optimizer.MetricsOptimizer`** - the notebook's composite scorer
  as a library class: the same seven reference values, the same per-family
  normalisation (`1 / (1 + value / reference)` for `MAE`/`MSE`, distance from
  reference for `Kurtosis`/`Skewness`, ratio elsewhere), the six weighting
  schemes, `Mean_Score`/`Best_Score`, `rank()`, spider plots with a reference
  ring, `print_results` and `print_best_metrics`.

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
- `MatthewsCorrelationCoefficient` matches `sklearn.metrics.matthews_corrcoef` for
  binary and, since the general confusion-matrix formula replaced the
  one-vs-rest average, for any number of classes (300/300 random multiclass
  samples now agree exactly).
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
