"""The thousand-slot zoo: the structure the whole arena rests on.

``build_zoo`` is imported by ``server.py`` and by ``build_site.py``, and the
published page prints its size. These tests pin the shape so a template edit
cannot quietly turn 1,000 slots into 999 or move an algorithm between families.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ARENA = Path(__file__).resolve().parents[2] / "docs" / "arena"


def _load(name: str):
    # ``zoo.py`` imports ``engine`` by bare name, as it does when run from
    # ``docs/arena``; keep the folder importable when this file runs alone.
    if str(ARENA) not in sys.path:
        sys.path.insert(0, str(ARENA))
    spec = importlib.util.spec_from_file_location(f"arena_{name}", ARENA / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def zoo():
    pytest.importorskip("sklearn")
    pytest.importorskip("pandas")
    return _load("zoo")


@pytest.fixture(scope="module")
def rows(zoo):
    return zoo.build_zoo()


def test_a_thousand_slots_with_a_stable_order(rows):
    assert len(rows) == 1000
    assert [row["slot"] for row in rows] == list(range(1000))
    assert len({row["id"] for row in rows}) == 1000


def test_five_hundred_per_family(rows):
    assert Counter(row["family"] for row in rows) == {
        "regression": 500,
        "classification": 500,
    }


def test_no_two_slots_are_the_same_configuration(rows):
    keys = {
        (row["family"], row["algorithm"], json.dumps(row["params"], sort_keys=True, default=str))
        for row in rows
    }
    assert len(keys) == len(rows)


def test_every_slot_carries_a_name_and_a_label(rows):
    for row in rows:
        assert row["algorithm"].strip()
        assert row["label"].strip()
        assert row["family"] in {"regression", "classification"}


def test_catalog_names_describe_the_zoo(rows, zoo):
    named = zoo.catalog_names()
    assert set(named) == {"regression", "classification"}
    from_zoo = {row.get("catalog") or row["algorithm"] for row in rows}
    # every name the zoo claims is really a configuration in it, and no family
    # repeats a name inside itself (the same name may serve both families)
    assert set(named["regression"]) | set(named["classification"]) <= from_zoo
    for family, names in named.items():
        assert len(names) == len(set(names)), family
    assert len(named["regression"]) == 47
    assert len(named["classification"]) == 47


def test_three_families_have_no_row_on_the_thousand_name_list(rows):
    catalog = _load("catalog")
    names = {entry["name"] for entry in catalog.load_catalog()}
    fitted = {row.get("catalog") or row["algorithm"] for row in rows}
    assert fitted - names == {"ExtraTree", "LinearSVR", "RidgeClassifier"}
