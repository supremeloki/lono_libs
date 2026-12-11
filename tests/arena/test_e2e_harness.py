"""The in-repo e2e harnesses, run as tests where Playwright is installed.

Both scripts are the ones the audit report cites: ``check_arena.py`` walks the
shelf, the catalogue, the notebook recipe and an uploaded table; and
``audit_accessibility.py`` measures 48 views for overflow, target size,
contrast, names, one h1 and reduced motion.

Playwright and its Chromium build are the ``e2e`` extra, not ``dev``: CI has no
browser, so here it skips with that reason instead of failing.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

ARENA = Path(__file__).resolve().parents[2] / "docs" / "arena"
E2E = ARENA / "e2e"

pytest.importorskip("playwright.sync_api", reason="pip install -e '.[e2e]'")


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, E2E / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


if str(E2E) not in sys.path:
    sys.path.insert(0, str(E2E))
check_arena = _load("check_arena")
audit_accessibility = _load("audit_accessibility")


def test_the_arena_walks_end_to_end() -> None:
    server = check_arena.serve(check_arena.SITE, 5098)
    base = "http://127.0.0.1:5098/"
    try:
        check_arena.wait_for(base)
        report, shortfalls = check_arena.walk(base, None, None)
    finally:
        server.shutdown()
    assert report["console_errors"] == []
    assert shortfalls == []
    assert report["landing_names"] == 1000
    assert report["landing_blocks"] == 19
    assert report["catalogue_cards"] == 19
    assert report["outside_rows"] == ["ExtraTree", "LinearSVR", "RidgeClassifier"]


def test_every_view_is_accessible() -> None:
    server = check_arena.serve(check_arena.SITE, 5097)
    base = "http://127.0.0.1:5097/"
    try:
        check_arena.wait_for(base)
        payload = audit_accessibility.run(base, None, None)
    finally:
        server.shutdown()
    failing = [view for view in payload["pages"] if audit_accessibility.is_failing(view)]
    assert len(payload["pages"]) == 48
    assert failing == []
