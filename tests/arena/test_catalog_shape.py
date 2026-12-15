"""The catalogue's shape, pinned: 1,000 names in nineteen categories.

The page quotes the source list verbatim, so a change in these numbers is a
change in what the user was promised.  The counts below are the real ones from
``catalog.json``; the docstring in ``catalog.py`` said "twenty categories" for a
while and nothing noticed, which is why the shape is a test and not a comment.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ARENA = Path(__file__).resolve().parents[2] / "docs" / "arena"

EXPECTED = {
    "Reinforcement Learning": 76,
    "Classification": 75,
    "Regression": 70,
    "Time Series Forecasting": 69,
    "Gradient and Mathematical Optimization": 61,
    "Clustering": 60,
    "Dimensionality Reduction and Feature Selection": 60,
    "Neural Architectures": 57,
    "Anomaly Detection": 56,
    "Computer Vision": 55,
    "Recommender Systems": 50,
    "Metaheuristics and Evolutionary": 50,
    "Ensemble Methods": 48,
    "Probabilistic and Statistical Inference": 45,
    "Natural Language Processing": 43,
    "Graph Learning": 42,
    "Generative Models": 35,
    "New 2026": 25,
    "Data Preprocessing and Pattern Mining": 23,
}


def _catalog():
    return json.loads((ARENA / "catalog.json").read_text(encoding="utf-8"))


def _module(name: str):
    spec = importlib.util.spec_from_file_location(f"arena_{name}", ARENA / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_a_thousand_entries_in_nineteen_categories() -> None:
    entries = _catalog()
    categories = {entry["category"] for entry in entries}
    assert len(entries) == 1000
    assert len(categories) == 19
    assert [entry["n"] for entry in entries] == list(range(1, 1001))


def test_every_category_keeps_its_count() -> None:
    counts: dict[str, int] = {}
    for entry in _catalog():
        counts[entry["category"]] = counts.get(entry["category"], 0) + 1
    assert counts == EXPECTED
    assert sum(counts.values()) == 1000


def test_every_category_has_a_reason_for_an_unimplemented_member() -> None:
    catalog = _module("catalog")
    reasons = catalog.CATEGORY_REASON
    categories = {entry["category"] for entry in _catalog()}
    # The three tabular families are scored without a family-wide excuse: their
    # members are either fitted or listed one by one in ``impl.BLOCKED``.
    tabular = {"Classification", "Regression", "Ensemble Methods"}
    assert set(reasons) == categories - tabular
    assert all(text.strip() for text in reasons.values())


def test_no_entry_is_left_without_a_state() -> None:
    catalog = _module("catalog")
    entries = catalog.load_catalog()
    assert {entry["state"] for entry in entries} == {"unimplemented"}
    assert all(entry["reason"].strip() for entry in entries)


def test_the_scored_run_covers_what_the_page_claims() -> None:
    path = ARENA / "site" / "data" / "catalog-synthetic.json"
    if not path.exists():  # the published data is built, not committed everywhere
        pytest.skip("the arena site data is not built in this checkout")
    data = json.loads(path.read_text(encoding="utf-8"))
    counts = data["counts"]
    assert sum(counts.values()) == 1000
    scored = counts["scored"]
    available = counts["available"]
    unimplemented = counts["unimplemented"]
    assert scored + available + unimplemented == 1000
    assert scored < 1000, "the page must not present the catalogue as implemented"
    # The page never carries a verdict we wrote for a name; only the data kind.
    assert all("reason" not in entry for entry in data["entries"])
    assert len(data["entries"]) == 1000
