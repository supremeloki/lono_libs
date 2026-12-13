"""Every family has a runnable example, and each reads the live registry.

The README listed ten families with no end-to-end example in this repository.
An example whose table is hard-coded would look right after a regression, so
this module loads each example, calls ``main()`` and recomputes every value
from the example's own ``INPUTS``.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import ModuleType

import pytest

import lono_libs as lono

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "families"
FAMILIES = lono.categories()

# The example files are named after their family, except the statistics one:
# a file called statistics.py sits first on sys.path when it runs as a script
# and then shadows the standard-library module of the same name that the
# package imports.
FILES = {family: family for family in FAMILIES}
FILES["statistics"] = "summary_statistics"


def _load(family: str) -> ModuleType:
    path = EXAMPLES / f"{FILES[family]}.py"
    spec = importlib.util.spec_from_file_location(f"example_family_{family}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_family_has_one_example() -> None:
    assert len(FAMILIES) == 10
    missing = [family for family in FAMILIES if not (EXAMPLES / f"{FILES[family]}.py").is_file()]
    assert missing == []


@pytest.mark.parametrize("family", FAMILIES)
def test_the_example_recomputes_from_the_registry(family: str) -> None:
    module = _load(family)
    values = module.main()
    inputs = module.INPUTS
    assert set(values) == set(inputs)
    assert len(values) >= 3
    for name, value in values.items():
        spec = lono.get_spec(name)
        assert spec.category == family
        assert math.isfinite(value)
        assert value == float(lono.get_metric(name)(*inputs[name]))


def test_the_examples_share_no_metric() -> None:
    seen = []
    for family in FAMILIES:
        seen.extend(_load(family).INPUTS)
    assert len(seen) == len(set(seen))
