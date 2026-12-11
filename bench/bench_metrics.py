"""Measure the cost of every metric so the README can quote a real number.

Run ``python bench/bench_metrics.py`` for the table, or
``python bench/bench_metrics.py --write docs/performance.md`` to refresh the
committed page.  The measurement is a single-process wall-clock sweep with a
warm-up pass: no allocations from the fixtures are timed, only the call.
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lono_libs  # noqa: E402
from tests._fixtures import fixture  # noqa: E402


def measure(repeats: int) -> list[tuple[str, str, float]]:
    rows: list[tuple[str, str, float]] = []
    cache: dict[str, tuple] = {}
    for name in lono_libs.list_metrics():
        kind = lono_libs.get_spec(name).kind
        if kind not in cache:
            cache[kind] = fixture(kind)
        y_true, y_pred = cache[kind]
        metric = lono_libs.get_metric(name)
        metric(y_true, y_pred)  # warm-up: import, JIT-free but caches attribute lookups
        best = float("inf")
        for _ in range(repeats):
            start = time.perf_counter()
            metric(y_true, y_pred)
            best = min(best, time.perf_counter() - start)
        rows.append((name, kind, best))
    return rows


def render(rows: list[tuple[str, str, float]], repeats: int) -> str:
    times = np.array([row[2] for row in rows])
    order = np.argsort(times)
    slowest = [rows[i] for i in order[-10:][::-1]]
    fastest = [rows[i] for i in order[:5]]
    total = float(times.sum())
    lines = [
        "# Metric performance",
        "",
        f"Measured on Python {platform.python_version()}, {platform.machine()}, "
        f"NumPy {np.__version__}, best of {repeats} calls after a warm-up call.",
        "",
        "| Statistic | Value |",
        "|---|---:|",
        f"| Metrics | {len(rows)} |",
        f"| Total sweep | {total * 1000:.1f} ms |",
        f"| Median call | {np.median(times) * 1e6:.0f} µs |",
        f"| 95th percentile | {np.percentile(times, 95) * 1e6:.0f} µs |",
        f"| Slowest call | {times.max() * 1e6:.0f} µs |",
        "",
        "## Ten slowest",
        "",
        "| Metric | Kind | Time |",
        "|---|---|---:|",
    ]
    lines += [f"| `{n}` | {k} | {t * 1e6:.0f} µs |" for n, k, t in slowest]
    lines += ["", "## Five fastest", "", "| Metric | Kind | Time |", "|---|---|---:|"]
    lines += [f"| `{n}` | {k} | {t * 1e6:.1f} µs |" for n, k, t in fastest]
    lines += [
        "",
        "The quadratic entries above are the ones that build an n x n table: the",
        "cluster-internal indices (`silhouette_*`, `c_index`, `dunn_index`), the",
        "pairwise agreement measures, and the two entropy estimators",
        "(`approximate_entropy`, `sample_entropy`) that compare every pair of",
        "subsequences. Their cost grows with the number of rows, not with the",
        "catalog; the median metric is one vectorised pass over 60-80 rows.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--write", type=Path, default=None)
    args = parser.parse_args()
    rows = measure(args.repeats)
    text = render(rows, args.repeats)
    if args.write:
        args.write.write_text(text, encoding="utf-8")
        print(f"written {args.write} ({len(rows)} metrics)")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
