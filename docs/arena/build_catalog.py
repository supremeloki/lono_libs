"""Rebuild ``catalog.json`` from the pasted source list of one thousand names.

    python build_catalog.py pasted-text.txt

The source file is a markdown dump: a ``## Category (count)`` heading per
category, then one ``N. Algorithm name`` line per entry.  The result is the
verbatim list the arena's catalogue tab quotes; nothing is renamed or dropped.
Entries whose name is not unique are left as they are - the numbering is the
identity used by the page.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
HEADING = re.compile(r"^##\s+(.+?)\s*\((\d+)\)\s*$")
ENTRY = re.compile(r"^\s*(\d+)\.\s+(.+?)\s*$")


def parse(text: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    category = None
    for line in text.splitlines():
        heading = HEADING.match(line)
        if heading:
            category = heading.group(1)
            continue
        entry = ENTRY.match(line)
        if entry and category:
            rows.append({"n": int(entry.group(1)), "name": entry.group(2), "category": category})
    return rows


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="the pasted markdown list")
    parser.add_argument("--out", type=Path, default=HERE / "catalog.json")
    args = parser.parse_args(argv)

    rows = parse(args.source.read_text(encoding="utf-8", errors="replace"))
    if not rows:
        print("no entries found - is the source the `## Category (n)` format?", file=sys.stderr)
        return 1

    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    counts = Counter(row["category"] for row in rows)
    print(f"{len(rows)} entries in {len(counts)} categories -> {args.out}")
    for category, count in counts.most_common():
        print(f"  {category:52s} {count:3d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
