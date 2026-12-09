"""The committed static site must be a fresh build, byte for byte.

``docs/arena/site`` is what a host without Python serves, so a stale copy silently
ships last week's bundle or last week's scores. ``build_site.py --check`` answers
that question; this test runs the same build into a temporary folder and compares
every file. It is the reason CI does not need a separate ``--check`` step.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ARENA = Path(__file__).resolve().parents[2] / "docs" / "arena"
SITE = ARENA / "site"


def _load(name: str):
    # ``build_site.py`` imports ``engine`` by bare name, like the harness does
    # when run from ``docs/arena``; keep the folder importable on its own.
    if str(ARENA) not in sys.path:
        sys.path.insert(0, str(ARENA))
    spec = importlib.util.spec_from_file_location(f"arena_{name}", ARENA / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def build_site():
    pytest.importorskip("sklearn")
    pytest.importorskip("pandas")
    return _load("build_site")


@pytest.fixture(scope="module")
def fresh(build_site, tmp_path_factory):
    return build_site.build(tmp_path_factory.mktemp("site") / "site")


def test_the_committed_site_is_a_fresh_build(build_site, fresh):
    problems = build_site.drift(fresh, SITE)
    assert problems == [], "\n".join(problems[:12])


def test_the_static_marker_and_relative_paths(build_site, fresh):
    html = (fresh / "index.html").read_text(encoding="utf-8")
    assert '<meta name="lono-static" content="1">' in html
    assert 'src="./static/bundle.js' in html
    assert 'href="./static/bundle.css' in html
    # no absolute asset URL: the site must work under /arena/ as well as at /
    assert 'src="/static/' not in html and 'href="/static/' not in html


def test_the_recipe_csv_matches_the_engine(build_site, fresh):
    engine = _load("engine")
    expected = engine.synthetic_frame().to_csv(index=False).splitlines()
    written = (fresh / "data" / "synthetic.csv").read_text(encoding="utf-8").splitlines()
    assert written == expected


def test_the_bundled_list_points_at_the_saved_run(fresh):
    bundled = json.loads((fresh / "data" / "bundled.json").read_text(encoding="utf-8"))
    saved = json.loads((ARENA / "runs" / "synthetic.json").read_text(encoding="utf-8"))
    assert bundled["static"] is True
    assert [dataset["id"] for dataset in bundled["datasets"]] == [saved["dataset"]["id"]]


def test_the_catalogue_copy_agrees_with_the_run(fresh):
    catalogue = json.loads(
        (fresh / "data" / "catalog-synthetic.json").read_text(encoding="utf-8")
    )
    saved = json.loads((ARENA / "runs" / "synthetic.json").read_text(encoding="utf-8"))
    scored = sorted({row["catalog"] for row in saved["results"] if not row.get("error")})
    assert catalogue["scored"] == scored
    assert len(catalogue["entries"]) == 1000
    assert sum(catalogue["counts"].values()) == 1000
    assert catalogue["unlisted"] == sorted(
        set(scored) - {entry["name"] for entry in catalogue["entries"]}
    )
