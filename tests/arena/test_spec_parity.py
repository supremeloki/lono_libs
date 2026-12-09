"""The browser engine and the Python engine must describe the same arena.

``docs/arena/ui/src/spec.js`` is generated from ``engine.py`` so the static page
can score a table without a server.  Generation is not a guarantee: the two can
drift the moment someone edits one side, and a drifted spec would silently label
a column or weight it differently in the browser.  This test is that guarantee.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ARENA = Path(__file__).resolve().parents[2] / "docs" / "arena"
SPEC = ARENA / "ui" / "src" / "spec.js"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"arena_{name}", ARENA / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _constant(source: str, name: str):
    match = re.search(rf"export const {name} = (.*?);\s*(?:export|$)", source, re.S)
    assert match, f"{name} is missing from {SPEC.name}"
    return json.loads(match.group(1))


@pytest.fixture(scope="module")
def engine():
    pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    return _load("engine")


@pytest.fixture(scope="module")
def spec():
    assert SPEC.exists(), f"{SPEC} is missing; regenerate it from engine.py"
    return SPEC.read_text(encoding="utf-8")


def test_the_browser_has_the_same_twenty_columns(engine, spec):
    assert _constant(spec, "METRICS") == engine.METRICS


def test_the_browser_has_the_same_seven_schemes(engine, spec):
    assert _constant(spec, "SCHEMES") == engine.SCHEMES


def test_the_browser_has_the_same_combine_keys(engine, spec):
    assert _constant(spec, "COMBINE_KEYS") == engine.COMBINE_KEYS


def test_the_saved_run_uses_the_same_columns(engine):
    """runs/synthetic.json is what the published page reads on first load."""
    run = json.loads((ARENA / "runs" / "synthetic.json").read_text(encoding="utf-8"))
    assert run["metrics"] == engine.METRICS
    assert run["schemes"] == engine.SCHEMES
    assert run["combine_keys"] == engine.COMBINE_KEYS
    assert run["zoo_size"] == len(run["results"]) == 1000
