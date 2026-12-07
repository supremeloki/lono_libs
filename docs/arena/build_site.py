"""Assemble a static copy of the arena, for hosts that cannot run Flask.

    python build_site.py          # -> site/

The wizard's three read-only endpoints (``/api/bundled``, ``/api/run/<slug>.json``
and ``/api/catalog``) are written to ``site/data/`` and the React bundle falls
back to those files when the API is absent (``getData`` in ``ui/src/lib.js``).
Fitting a new table still needs ``python server.py``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import catalog as catalog_module
from zoo import catalog_names

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "site"
STATIC = ROOT / "static"
RUNS = ROOT / "runs"
DATA = SITE / "data"

SLUGS = ("pima", "synthetic")


def main() -> None:
    if SITE.exists():
        shutil.rmtree(SITE)
    (SITE / "static").mkdir(parents=True)
    (DATA).mkdir(parents=True)

    for asset in STATIC.iterdir():
        target = SITE / "static" / asset.name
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
    (SITE / "index.html").write_text(html, encoding="utf-8")

    datasets = []
    for slug in SLUGS:
        payload = json.loads((RUNS / f"{slug}.json").read_text(encoding="utf-8"))
        datasets.append(payload["dataset"])
        (DATA / f"{slug}.json").write_text(
            (RUNS / f"{slug}.json").read_text(encoding="utf-8"), encoding="utf-8"
        )

        scored = {row["catalog"] for row in payload["results"] if not row.get("error")}
        available = set()
        for family in ("regression", "classification"):
            available.update(catalog_names().get(family, []))
        entries = catalog_module.catalogue_with_states(scored, available)
        (DATA / f"catalog-{slug}.json").write_text(
            json.dumps(
                {
                    "entries": entries,
                    "counts": catalog_module.counts(entries),
                    "scored": sorted(scored),
                    "unlisted": sorted(scored - {entry["name"] for entry in entries}),
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )

    (DATA / "bundled.json").write_text(
        json.dumps({"static": True, "datasets": datasets}, separators=(",", ":")),
        encoding="utf-8",
    )
    total = sum(path.stat().st_size for path in SITE.rglob("*") if path.is_file())
    print(f"built {SITE}  ({total / 1_048_576:.2f} MB)")


if __name__ == "__main__":
    main()
