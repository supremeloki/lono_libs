"""The committed metric reference is a fresh generation of the registry.

``docs/metrics-reference.md`` is produced by ``lono docs`` and nothing compared
the two, so the file still said "LONO 2.0.0 ships 1000 metrics" a release after
the version moved to 2.1.0. A generated document that nobody regenerates is a
document about a library that no longer exists.
"""

from __future__ import annotations

from pathlib import Path

import lono_libs as lono
from lono_libs import cli

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs" / "metrics-reference.md"


def test_the_reference_matches_the_registry(tmp_path: Path) -> None:
    target = tmp_path / "reference.md"
    assert cli.main(["docs", str(target)]) == 0
    assert target.read_text(encoding="utf-8") == REFERENCE.read_text(encoding="utf-8")


def test_every_registered_metric_has_a_row(tmp_path: Path) -> None:
    text = REFERENCE.read_text(encoding="utf-8")
    missing = [spec.name for spec in lono.all_specs() if f"`{spec.name}`" not in text]
    assert missing == []
