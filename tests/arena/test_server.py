"""The local Flask host: every endpoint the wizard calls, without a socket.

``server.py`` builds the thousand-slot zoo at import time, which is the slow part
of this file; the tests then talk to Flask's test client, so no port is opened
and no thread is left behind.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ARENA = Path(__file__).resolve().parents[2] / "docs" / "arena"


def _load(name: str):
    # ``server.py`` and ``zoo.py`` import each other by bare name, the way they
    # do when the harness is run from ``docs/arena``. Without this the file only
    # passes when another test module happened to leave the folder importable.
    if str(ARENA) not in sys.path:
        sys.path.insert(0, str(ARENA))
    spec = importlib.util.spec_from_file_location(f"arena_{name}", ARENA / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def server():
    pytest.importorskip("flask")
    pytest.importorskip("sklearn")
    pytest.importorskip("pandas")
    module = _load("server")
    module._bundled()
    return module


@pytest.fixture(scope="module")
def client(server):
    return server.app.test_client()


@pytest.fixture(scope="module")
def saved():
    return json.loads((ARENA / "runs" / "synthetic.json").read_text(encoding="utf-8"))


def test_the_page_is_served_from_disk(client):
    response = client.get("/")
    assert response.status_code == 200
    body = response.get_data(as_text=True)
    assert '<div id="root">' in body
    # the Flask copy is not the static copy, so it must not carry the marker
    assert 'name="lono-static"' not in body


def test_the_bundle_is_served(client):
    response = client.get("/static/bundle.js")
    assert response.status_code == 200
    assert len(response.get_data()) > 100_000


def test_health_reports_the_zoo_size(client):
    assert client.get("/api/health").get_json() == {"ok": True, "zoo": 1000}


def test_one_bundled_dataset_with_five_features(client):
    body = client.get("/api/bundled").get_json()
    assert len(body["datasets"]) == 1
    summary = body["datasets"][0]
    assert summary["features"] == ["x1", "x2", "x3", "x4", "x5", "target"]
    assert summary["rows"] == 1000
    assert summary["numericFeatures"] == 6


def test_catalogue_for_a_saved_run_matches_its_rows(client, saved):
    body = client.get("/api/catalog?run=synthetic").get_json()
    assert len(body["entries"]) == 1000
    assert sum(body["counts"].values()) == 1000
    scored = {row["catalog"] for row in saved["results"] if not row.get("error")}
    assert body["scored"] == sorted(scored)
    assert body["counts"]["scored"] == 71
    assert len(body["unlisted"]) == 3


def test_catalogue_without_a_run_counts_nothing_as_scored(client):
    body = client.get("/api/catalog").get_json()
    assert body["counts"]["scored"] == 0
    assert sum(body["counts"].values()) == 1000


def test_a_saved_run_is_served_and_an_unknown_one_is_not(client):
    response = client.get("/api/run/synthetic.json")
    assert response.status_code == 200
    assert response.get_json()["zoo_size"] == 1000
    assert client.get("/api/run/nope.json").status_code == 404


def test_unknown_jobs_and_datasets_are_reported(client):
    assert client.get("/api/job/nope").get_json() == {"error": "unknown job"}
    body = client.post("/api/preview", json={"datasetId": "nope", "target": "target"})
    assert body.status_code == 404
    assert body.get_json() == {"error": "unknown dataset"}


def test_preview_prepares_the_notebook_recipe(client, server, saved):
    dataset_id = next(iter(server.DATASETS))
    body = client.post(
        "/api/preview", json={"datasetId": dataset_id, "target": "target"}
    ).get_json()
    assert body["task"] == saved["prepared"]["task"]
    assert body["features_in"] == saved["prepared"]["features_in"]
    assert body["features_out"] == saved["prepared"]["features_out"]
    assert body["rows_train"] == saved["prepared"]["rows_train"]


def test_preview_without_a_target_fits_the_last_numeric_column(client):
    csv = "a,b\n" + "\n".join(f"{i},{i * 2}" for i in range(1, 13))
    body = client.post("/api/preview", json={"csv": csv})
    assert body.status_code == 200
    prepared = body.get_json()
    assert prepared["target"] == "b"
    assert prepared["features_in"] == 1


def test_the_last_numeric_column_rule(server):
    import pandas as pd

    assert server._last_numeric_column(pd.DataFrame({"a": [1, 2], "b": [3, 4]})) == "b"
    assert server._last_numeric_column(pd.DataFrame({"a": ["x", "y"]})) is None


def test_a_pasted_table_becomes_a_dataset(client):
    rows = "\n".join(f"{i},{i * 2},{i * 3 + 1}" for i in range(120))
    csv = "a,b,c\n" + rows
    body = client.post("/api/dataset", json={"name": "pasted.csv", "csv": csv}).get_json()
    assert body["rows"] == 120
    assert body["numericFeatures"] == 3
    assert body["id"]


def test_a_broken_table_is_a_four_hundred_with_a_message(client):
    response = client.post("/api/dataset", json={"name": "empty.csv", "csv": ""})
    assert response.status_code == 400
    assert "error" in response.get_json()
