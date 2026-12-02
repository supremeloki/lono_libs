# Contributing to LONO

Thanks for taking the time to improve `lono_libs`.  This guide covers the v2
architecture, the metric contract and the checks a pull request has to pass.

## Development setup

```bash
git clone https://github.com/supremeloki/lono_libs.git
cd lono_libs

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -e ".[dev]"
python -m pytest -q
```

The core library only needs NumPy.  `pip install -e ".[models]"` adds
scikit-learn, pandas and scipy for the model zoo and the benchmark;
`pip install -e ".[all]"` also pulls the optional boosters.

Useful commands:

```bash
make test        # full suite
make test-fast   # skip the 1000-metric sweep
make lint        # ruff check + ruff format --check
make format      # apply fixes
make docs        # regenerate docs/metrics-reference.md
make demo        # benchmark the scikit-learn model zoo
make build       # sdist + wheel
```

## The v2 architecture

- `src/lono_libs/types.py` — `MetricSpec`, `MetricResult`, `CATEGORIES`,
  `INPUT_KINDS`, `UnknownMetricError`.
- `src/lono_libs/registry.py` — registration, lookup, search, snapshots and
  `assert_catalog()`.
- `src/lono_libs/metrics/<family>.py` — the ten families, 100 metrics each.
- `src/lono_libs/evaluation/` — registry evaluator, `ModelBenchmark`, reports.
- `src/lono_libs/cli.py` — the `lono` command.
- `src/lono_libs/classification/` and `src/lono_libs/regression/` — the 1.x class API,
  now thin wrappers that must stay numerically identical to the registry
  versions.

A family module ends with a catalog block:

```python
C = Category("classification", kind="labels").add
C("accuracy", "share of exactly correct labels", lambda y, p: float(np.mean(y == p)))
C("hamming_loss", "share of disagreeing labels", lambda y, p: float(np.mean(y != p)))
```

The first argument is the public name (`snake_case`, unique across all ten
families), the second is the formula shown by `lono info` and the generated
docs, and the callable receives `(y_true, y_pred)` in the shape declared by the
category's input kind.

### Adding a metric

1. Add one line to the correct family module.
2. Keep the total at exactly 100 per family — `assert_catalog()` runs on import
   and fails with a precise message otherwise.
3. Make sure the result is a finite scalar for the fixture of its input kind
   (`tests/_fixtures.py`).
4. If a reference implementation exists, add a comparison to
   `tests/test_golden.py`.
5. Regenerate the reference: `make docs`.

Metrics must not mutate their inputs, must be deterministic, and should return
`0.0` (or the documented neutral value) for empty input instead of raising.

### Input kinds

| Kind | `y_true` / `y_pred` |
|---|---|
| `labels` | 1-D class labels |
| `multilabel` | 2-D binary indicator matrix |
| `scores` | binary labels + 1-D scores |
| `proba` | labels + `(n, k)` probabilities |
| `continuous` | two 1-D real vectors |
| `series` | two 1-D time series (optional training series) |
| `vectors` | two numeric vectors |
| `strings` | two strings |
| `discrete` | two sequences of discrete symbols |
| `ratings` | two raters or a `(n_subjects, n_raters)` matrix |
| `features_labels` | feature matrix + cluster labels |
| `clusters` | two cluster-label vectors |
| `distribution_*` | values + `(n, k)` distribution parameters |
| `intervals` | values + `(n, 2)` lower/upper bounds |
| `samples` | values + `(n, n_samples)` forecast draws |

## Routing style

- 100-character lines, `ruff check` and `ruff format`.
- Type hints on public functions and classes.
- `from __future__ import annotations` at the top of every module.
- No new required dependencies.  Optional imports must be guarded and the
  feature must degrade with a clear error message.

## Tests

Every change needs a test.  The suite is organised by responsibility:

| File | What it protects |
|---|---|
| `tests/test_catalog.py` | ten families × 100 metrics, unique names, valid metadata |
| `tests/test_contract.py` | every metric runs on its declared input kind |
| `tests/test_golden.py` | agreement with scikit-learn and scipy |
| `tests/test_registry.py` | lookup, search, duplicate and invalid registration |
| `tests/test_evaluation.py` | `evaluate`/`compare`/`Evaluator` |
| `tests/test_benchmark.py` | leaderboard, scoring direction, exports |
| `tests/test_cli.py` | every CLI command |
| `tests/test_models.py` | optional model zoo |
| `tests/test_legacy_compat.py` | 1.x classes, `get_all_metrics`, `Evaluator` |

## Commits and pull requests

- Branch from `main`; `dev` is the integration branch for larger changes.
- Use an imperative subject (`Add crps_laplace metric`, `Fix multiclass ROC AUC`).
- Keep the change focused; one logical change per commit.
- Describe the behaviour change and the tests that prove it.
- All CI jobs must pass: lint, tests on Python 3.9–3.13, wheel smoke test.

## Reporting bugs

Open an issue with the LONO version (`lono_libs.__version__`), Python version,
a minimal reproduction and the full traceback.  For a wrong metric value,
include the reference implementation you compared against.

## Code of conduct

Be respectful, assume good faith and keep feedback about the code.  Harassment
or personal attacks are not tolerated.  Report serious issues privately to the
maintainers listed in `pyproject.toml`.
