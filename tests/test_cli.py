"""Tests for the command line interface."""

from __future__ import annotations

import json

import pytest

import lono_libs as lono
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


def test_info_json(capsys):
    assert main(["info", "accuracy", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["name"] == "accuracy"
    assert payload["category"] == "classification"


def test_info_prints_notes_when_the_metric_has_them(capsys):
    assert lono.get_spec("err_at_5").notes, "the alias notes must reach the spec"
    assert main(["info", "err_at_5"]) == 0
    assert "notes:" in capsys.readouterr().out


def test_search_restricted_to_a_category(capsys):
    assert main(["search", "distance", "--category", "distance"]) == 0
    output = capsys.readouterr().out
    assert "distance" in output


def test_version_is_reported(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert lono.__version__ in capsys.readouterr().out


def test_demo_regression_writes_a_leaderboard_and_json(tmp_path, capsys):
    board = tmp_path / "board.json"
    assert main(["demo", "--task", "regression", "--samples", "40", "--json", str(board)]) == 0
    output = capsys.readouterr().out
    assert "regression leaderboard" in output
    assert board.exists() and board.stat().st_size > 0


def test_demo_classification_reports_the_best_model(capsys):
    assert main(["demo", "--task", "classification", "--samples", "40", "--seed", "3"]) == 0
    assert "classification leaderboard" in capsys.readouterr().out
