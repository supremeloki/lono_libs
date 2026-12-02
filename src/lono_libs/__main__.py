"""Allow ``python -m lono_libs``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
