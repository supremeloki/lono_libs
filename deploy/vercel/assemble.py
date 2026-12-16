"""Assemble the Vercel project: static site plus the Python function around it.

    python deploy/vercel/assemble.py --out ../lono-vercel
    cd ../lono-vercel && vercel deploy --prod

Why a script: the function imports ``server``, which imports the whole arena
engine; a folder that happens to be missing one module still deploys and then
answers 500 on every request. Building it from the repository, every time, makes
that class of half-copy impossible.

The static copy is written without the ``lono-static`` marker, so the page probes
``/api/health`` and lets the deployed function do the fitting instead of falling
back to the browser engine.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARENA = ROOT / "docs" / "arena"
HERE = Path(__file__).resolve().parent

# What the function itself needs: no ui/, no e2e/, no build scripts.
MODULES = ("server.py", "catalog.py", "engine.py", "impl.py", "extra.py", "zoo.py")


def build(out: Path) -> Path:
    if out.exists():
        shutil.rmtree(out)
    (out / "api").mkdir(parents=True)
    arena = out / "arena"
    (arena / "runs").mkdir(parents=True)

    for name in ("index.py",):
        shutil.copy2(HERE / "api" / name, out / "api" / name)
    for name in ("vercel.json", "requirements.txt"):
        shutil.copy2(HERE / name, out / name)

    for name in MODULES:
        shutil.copy2(ARENA / name, arena / name)
    shutil.copy2(ARENA / "catalog.json", arena / "catalog.json")
    # The one run the catalogue endpoint reads; everything else is generated.
    shutil.copy2(ARENA / "runs" / "synthetic.json", arena / "runs" / "synthetic.json")

    subprocess.run(
        [sys.executable, str(ARENA / "build_site.py"), "--out", str(out / "public")],
        check=True,
        cwd=str(ARENA),
    )
    page = (out / "public" / "index.html").read_text(encoding="utf-8")
    page = page.replace('<meta name="lono-static" content="1">\n', "")
    (out / "public" / "index.html").write_text(page, encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="folder to fill")
    args = parser.parse_args()

    out = build(args.out.resolve())
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"assembled {out} ({total / 1_048_576:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
