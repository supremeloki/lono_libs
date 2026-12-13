"""The migration table must name metrics that exist with the declared kind.

A migration guide that maps a 1.x class to a 2.x function which was renamed
again is worse than no guide: it sends the user to an `UnknownMetricError`.
This test parses the table in ``docs/migration.md`` and checks every row against
the registry.
"""

from __future__ import annotations

import re
from pathlib import Path

import lono_libs as lono

ROOT = Path(__file__).resolve().parents[1]
MIGRATION = ROOT / "docs" / "migration.rst"
INDEX = ROOT / "docs" / "index.rst"

ENTRY = re.compile(r"^``(?P<cls>\w+)``\n    ``(?P<fn>\w+)`` \((?P<kind>\w+)\)$", re.MULTILINE)


def rows() -> list[tuple[str, str, str]]:
    text = MIGRATION.read_text(encoding="utf-8")
    return [(m["cls"], m["fn"], m["kind"]) for m in ENTRY.finditer(text)]


def test_the_page_is_in_the_documentation_toctree() -> None:
    assert "migration" in INDEX.read_text(encoding="utf-8")


def test_the_table_is_not_empty_and_every_row_resolves() -> None:
    table = rows()
    assert len(table) >= 10
    for cls, fn, kind in table:
        spec = lono.get_spec(fn)
        assert spec.kind == kind, f"{fn} is {spec.kind}, the table says {kind}"


def test_the_1x_class_names_still_exist() -> None:
    import lono_libs.classification as classification

    for cls, _, _ in rows():
        if cls == "ROCAUC":
            assert cls in classification.__all__
            continue
        if cls in ("MAE", "MSE", "R2Score"):
            continue
        assert cls in classification.__all__, f"{cls} was dropped from the 1.x API"
