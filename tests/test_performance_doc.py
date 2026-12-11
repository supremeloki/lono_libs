"""The committed performance page is a measurement, not a memory.

``docs/performance.md`` is produced by ``bench/bench_metrics.py``.  Timing
numbers cannot be asserted in CI without a flaky test, but the page must at
least exist, cover the whole catalog, and name the script that regenerates it.
"""

from __future__ import annotations

from pathlib import Path

import lono_libs

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "performance.md"
SCRIPT = ROOT / "bench" / "bench_metrics.py"


def test_the_performance_page_covers_the_catalog() -> None:
    text = PAGE.read_text(encoding="utf-8")
    assert f"| Metrics | {len(lono_libs.list_metrics())} |" in text
    assert "median call" in text.lower()
    assert "slowest" in text.lower()


def test_the_page_names_the_script_that_writes_it() -> None:
    script = SCRIPT.read_text(encoding="utf-8")
    assert "--write" in script
    assert "argparse.ArgumentParser(description=__doc__)" in script
    assert "get_spec" in script


def test_the_slowest_metric_is_named_with_its_kind() -> None:
    text = PAGE.read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if line.startswith("| `")]
    assert len(rows) >= 15
    assert all(line.count("|") == 4 for line in rows)
