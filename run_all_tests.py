"""Run the LONO test suite.

This file exists for people who are used to the 1.x entry point.  The suite is
plain pytest, so the script simply forwards its arguments:

    python run_all_tests.py            # full suite
    python run_all_tests.py -k golden  # any pytest option works
"""

from __future__ import annotations

import sys

import pytest


def main() -> int:
    return int(pytest.main(["tests", *sys.argv[1:]]))


if __name__ == "__main__":
    raise SystemExit(main())
