"""Every 1.x import path still resolves and still computes something.

``lono_libs.classification.accuracy`` is a three-line re-export of the class in
``lono_libs.classification``. Those files were at 0% coverage: a rename in the
family package would have broken a documented public path without a single red
test.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from ._fixtures import fixture

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "lono_libs"
FAMILIES = ("classification", "regression")


def _modules() -> list[tuple[str, str]]:
    found = []
    for family in FAMILIES:
        for path in sorted((PACKAGE / family).glob("*.py")):
            if path.stem == "__init__":
                continue
            found.append((family, path.stem))
    return found


MODULES = _modules()


def test_there_is_one_module_per_documented_metric() -> None:
    # Ten classification and six regression paths, the 1.x surface.
    assert len(MODULES) == 16


@pytest.mark.parametrize(("family", "stem"), MODULES, ids=[f"{f}.{s}" for f, s in MODULES])
def test_the_path_exports_the_same_class_as_the_family(family: str, stem: str) -> None:
    module = importlib.import_module(f"lono_libs.{family}.{stem}")
    family_module = importlib.import_module(f"lono_libs.{family}")
    exported = getattr(module, "__all__", [])
    assert exported == [path for path in exported if hasattr(family_module, path)]
    assert len(exported) == 1
    assert getattr(module, exported[0]) is getattr(family_module, exported[0])


@pytest.mark.parametrize(("family", "stem"), MODULES, ids=[f"{f}.{s}" for f, s in MODULES])
def test_the_class_still_computes(family: str, stem: str) -> None:
    module = importlib.import_module(f"lono_libs.{family}.{stem}")
    cls = getattr(module, module.__all__[0])
    instance = cls()
    kind = "labels" if family == "classification" else "continuous"
    y_true, y_pred = fixture(kind)
    try:
        value = instance.calculate(y_true, y_pred)
    except NotImplementedError:
        # LogLoss and ROCAUC only accept probability scores, by design.
        y_true, proba = fixture("proba")
        value = instance.calculate_from_proba(y_true, proba)
    assert value is not None


def test_the_module_does_not_shadow_the_class() -> None:
    """``from pkg.LogLoss import LogLoss`` must not break ``from pkg import LogLoss``."""

    import lono_libs.classification as package

    before = package.LogLoss
    importlib.import_module("lono_libs.classification.LogLoss")
    assert package.LogLoss is before
    assert isinstance(package.LogLoss, type)
