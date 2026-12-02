# LONO 2.x — common developer tasks.
#
#   make install     install the package with the model extras
#   make test        run the full test suite
#   make lint        check style and imports
#   make format      auto-fix style and imports
#   make docs        regenerate docs/metrics-reference.md
#   make build       build sdist + wheel
#   make demo        benchmark the scikit-learn model zoo
#   make clean       remove caches and build artefacts

PYTHON ?= python
PIP ?= $(PYTHON) -m pip

.PHONY: help install install-dev test test-fast lint format docs build demo clean

help:
	@echo "install      install the package with the [models] extra"
	@echo "install-dev  install every development dependency"
	@echo "test         run the complete test suite"
	@echo "test-fast    run the tests without the 1000-metric contract sweep"
	@echo "lint         ruff check + format --check"
	@echo "format       ruff check --fix + format"
	@echo "docs         regenerate docs/metrics-reference.md"
	@echo "build        build sdist and wheel into dist/"
	@echo "demo         benchmark the built-in scikit-learn model zoo"
	@echo "clean        delete caches, build output and coverage files"

install:
	$(PIP) install -e ".[models]"

install-dev:
	$(PIP) install -e ".[models,dev,docs]"

test:
	$(PYTHON) -m pytest

test-fast:
	$(PYTHON) -m pytest -q --ignore=tests/test_contract.py

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

docs:
	PYTHONPATH=src $(PYTHON) -m lono_libs docs docs/metrics-reference.md

build:
	$(PYTHON) -m build

demo:
	PYTHONPATH=src $(PYTHON) -m lono_libs demo

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .coverage htmlcov
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
	find . -name "*.pyc" -delete
