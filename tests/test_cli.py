"""Tests for the command line interface."""

from __future__ import annotations

import json

from lono_libs.cli import main


def test_list_all(capsys):
    assert main(["list"]) == 0
    output = capsys.readouterr().out
    assert "1000 metrics" in output
    assert "classification 100" in output


def test_list_one_category(capsys):
    assert main(["list", "regression"]) == 0
    output = capsys.readouterr().out
    assert "regression: 100 metrics" in output
    assert "mae" in output


def test_list_json(capsys):
    assert main(["list", "distance", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 100


def test_info(capsys):
    assert main(["info", "roc_auc"]) == 0
    output = capsys.readouterr().out
    assert "roc_auc" in output
    assert "scores" in output


def test_info_unknown_metric(capsys):
    assert main(["info", "nope"]) == 1
    assert "Unknown metric" in capsys.readouterr().err


def test_search(capsys):
    assert main(["search", "kappa"]) == 0
    assert "kappa" in capsys.readouterr().out


def test_search_without_match(capsys):
    assert main(["search", "zzzzzz"]) == 1
    assert "no metric matches" in capsys.readouterr().out


def test_docs_generation(tmp_path):
    target = tmp_path / "reference.md"
    assert main(["docs", str(target)]) == 0
    text = target.read_text(encoding="utf-8")
    assert "# Metric reference" in text
    assert text.count("| `") == 1000
