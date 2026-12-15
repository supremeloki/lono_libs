"""Assemble a static copy of the arena, for hosts that cannot run Flask.

    python build_site.py              # -> site/
    python build_site.py --check      # rebuild in a temp dir and fail on drift
    python build_site.py --out /tmp/x # build somewhere else

The wizard's three read-only endpoints (``/api/bundled``, ``/api/run/<slug>.json``
and ``/api/catalog``) are written to ``site/data/`` and the React bundle falls
back to those files when the API is absent (``getData`` in ``ui/src/lib.js``).
Fitting a new table happens in the browser (``ui/src/browser.js``), so the
static build carries the notebook's recipe as ``data/synthetic.csv`` and the
page can parse and fit it without a server.

``--check`` is the guard against a stale committed copy: it builds into a
temporary folder and compares every file byte for byte with ``site/``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import List, Tuple

import catalog as catalog_module
import engine
from zoo import catalog_names

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "site"
STATIC = ROOT / "static"
RUNS = ROOT / "runs"

SLUGS = ("synthetic",)


def build(out: Path) -> Path:
    """Write the whole static site into ``out``; return it."""
    if out.exists():
        shutil.rmtree(out)
    data = out / "data"
    (out / "static").mkdir(parents=True)
    data.mkdir(parents=True)

    for asset in STATIC.iterdir():
        target = out / "static" / asset.name
        if asset.is_dir():
            shutil.copytree(asset, target)
        else:
            shutil.copy2(asset, target)

    html = (STATIC / "index.html").read_text(encoding="utf-8")
    html = html.replace('href="/static/', 'href="./static/').replace(
        'src="/static/', 'src="./static/'
    )
    marker = '<meta name="lono-static" content="1">\n'
    html = html.replace("</head>", marker + "</head>", 1)
    (out / "index.html").write_text(html, encoding="utf-8")

    datasets = []
    for slug in SLUGS:
        payload = json.loads((RUNS / f"{slug}.json").read_text(encoding="utf-8"))
        datasets.append(payload["dataset"])
        (data / f"{slug}.json").write_text(
            (RUNS / f"{slug}.json").read_text(encoding="utf-8"), encoding="utf-8"
        )

        scored = {row["catalog"] for row in payload["results"] if not row.get("error")}
        available = set()
        for family in ("regression", "classification"):
            available.update(catalog_names().get(family, []))
        entries = catalog_module.catalogue_with_states(scored, available)
        # The reason table is a maintainer note; the page gets names and states,
        # never a verdict text of our own writing.
        public = [{k: v for k, v in entry.items() if k != "reason"} for entry in entries]
        (data / f"catalog-{slug}.json").write_text(
            json.dumps(
                {
                    "entries": public,
                    "counts": catalog_module.counts(entries),
                    "scored": sorted(scored),
                    "unlisted": sorted(scored - {entry["name"] for entry in public}),
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )

    # The recipe as a real CSV: same frame the run above was fitted on, so the
    # in-tab engine can parse it, prepare it and reproduce the columns. The
    # terminator is pinned so Windows and Linux write the same bytes.
    engine.synthetic_frame().to_csv(data / "synthetic.csv", index=False, lineterminator="\n")

    (data / "bundled.json").write_text(
        json.dumps({"static": True, "datasets": datasets}, separators=(",", ":")),
        encoding="utf-8",
    )
    return out


def _same_bytes(left: bytes, right: bytes) -> bool:
    """Equal, allowing CRLF vs LF: git normalises on checkout, Python may not."""
    if left == right:
        return True
    return left.replace(b"\r\n", b"\n") == right.replace(b"\r\n", b"\n")


def _same_csv(left: bytes, right: bytes) -> Tuple[bool, str]:
    """Same table to within 1e-12.

    numpy's normal() draws can differ in the last digit between releases, so a
    byte comparison would flag the recipe as stale on a machine with a different
    numpy. The numbers on the page do not move at that scale; a real change does.
    """
    import csv
    import io

    rows_left = list(csv.reader(io.StringIO(left.decode("utf-8"))))
    rows_right = list(csv.reader(io.StringIO(right.decode("utf-8"))))
    if len(rows_left) != len(rows_right):
        return False, f"{len(rows_left)} rows vs {len(rows_right)}"
    for index, (a, b) in enumerate(zip(rows_left, rows_right)):
        if len(a) != len(b):
            return False, f"row {index + 1}: {len(a)} columns vs {len(b)}"
        for col, (x, y) in enumerate(zip(a, b)):
            if x == y:
                continue
            try:
                if abs(float(x) - float(y)) <= 1e-12 * max(1.0, abs(float(x))):
                    continue
            except ValueError:
                pass
            return False, f"row {index + 1} column {col}: {x!r} != {y!r}"
    return True, ""


def _first_difference(left: bytes, right: bytes) -> str:
    left_lines = left.replace(b"\r\n", b"\n").split(b"\n")
    right_lines = right.replace(b"\r\n", b"\n").split(b"\n")
    for index, (a, b) in enumerate(zip(left_lines, right_lines)):
        if a != b:
            return f"line {index + 1}: {a[:60]!r} != {b[:60]!r}"
    return f"{len(left_lines)} lines vs {len(right_lines)}"


def drift(built: Path, committed: Path) -> List[str]:
    """Relative paths that differ between a fresh build and the committed copy."""
    fresh = {path.relative_to(built) for path in built.rglob("*") if path.is_file()}
    old = {path.relative_to(committed) for path in committed.rglob("*") if path.is_file()}
    problems = [f"missing from site/: {path}" for path in sorted(fresh - old)]
    problems += [f"not produced by the build: {path}" for path in sorted(old - fresh)]
    for path in sorted(fresh & old):
        left = (built / path).read_bytes()
        right = (committed / path).read_bytes()
        if path.suffix == ".csv":
            same, detail = _same_csv(left, right)
            if not same:
                problems.append(f"differs: {path} ({detail})")
            continue
        if not _same_bytes(left, right):
            problems.append(f"differs: {path} ({_first_difference(left, right)})")
    return problems


def total_bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the static arena.")
    parser.add_argument("--out", type=Path, default=SITE, help="output folder")
    parser.add_argument(
        "--check",
        action="store_true",
        help="rebuild in a temp folder and fail if site/ is stale",
    )
    args = parser.parse_args()

    if args.check:
        if not SITE.exists():
            print("site/ does not exist; run without --check first")
            return 1
        with tempfile.TemporaryDirectory() as tmp:
            fresh = build(Path(tmp) / "site")
            problems = drift(fresh, SITE)
        if problems:
            print("site/ is stale:")
            for problem in problems[:12]:
                print(f"  {problem}")
            return 1
        print("site/ matches a fresh build")
        return 0

    built = build(args.out)
    print(f"built {built}  ({total_bytes(built) / 1_048_576:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
