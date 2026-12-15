"""The 1,000-algorithm catalogue, and which of them can actually be fitted here.

``pasted-text.txt`` lists a thousand named algorithms.  The parsed list carries
nineteen category headings - the docstring used to say twenty, and the data has
never had more than nineteen, so the text was wrong and the counts below are the
record: 1000 entries, 19 categories, the largest Reinforcement Learning with 76
and the smallest Data Preprocessing and Pattern Mining with 23.  This module
keeps that list verbatim (``catalog.json``) and adds the only thing the list does
not say: whether a class of algorithm can be fitted on one numeric table with a
single target column.

Every entry has one of three states:

``scored``      an implementation exists in this environment, a configuration of
                it is in the zoo, and it is scored on all twenty metrics.
``available``   an implementation exists but no configuration made it into this
                1,000-slot zoo (the grid was full).
``unimplemented``  nothing in this repository fits it yet; what it would need is
                kept inside the build for the maintainers and never published
                as a per-name verdict.  These are never scored and never
                invented.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
CATALOG_PATH = HERE / "catalog.json"

# ``catalogue_with_states`` needs the sibling ``impl`` module, and the harness is
# run both as a script (where this folder is already importable) and from the
# repository root (where it is not).
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# Categories whose members do not fit "one numeric table, one target column".
CATEGORY_REASON = {
    "Clustering": "needs unlabelled groups, not a target column",
    "Dimensionality Reduction and Feature Selection": "a transform, not a predictor",
    "Anomaly Detection": "needs an anomaly label or a contamination prior",
    "Recommender Systems": "needs a user × item interaction matrix",
    "Time Series Forecasting": "needs an ordered sequence, not i.i.d. rows",
    "Reinforcement Learning": "needs an environment and a reward signal",
    "Gradient and Mathematical Optimization": "an optimiser, not a predictor",
    "Metaheuristics and Evolutionary": "an optimiser, not a predictor",
    "Neural Architectures": "needs a tensor pipeline; only MLP applies to a table",
    "Generative Models": "models a distribution, not a target column",
    "Computer Vision": "needs images",
    "Natural Language Processing": "needs text",
    "Graph Learning": "needs edges",
    "Probabilistic and Statistical Inference": "inference on a model, not a fitted predictor",
    "Data Preprocessing and Pattern Mining": "a preprocessing step, not a predictor",
    "New 2026": "no implementation in this build's zoo",
}


def load_catalog() -> List[Dict[str, Any]]:
    entries = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    for entry in entries:
        entry.setdefault("state", "unimplemented")
        entry.setdefault(
            "reason",
            CATEGORY_REASON.get(entry["category"], "no implementation in this build's zoo"),
        )
    return entries


def _by_name(entries: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {entry["name"]: entry for entry in entries}


def catalogue_with_states(scored: set[str], available: set[str]) -> List[Dict[str, Any]]:
    """Attach the real state to every entry.

    ``scored``    algorithm names that appear in the scored run.
    ``available`` algorithm names with an implementation but no scored slot.
    """
    import impl

    entries = load_catalog()
    for entry in entries:
        if entry["name"] in scored:
            entry["state"], entry["reason"] = "scored", None
        elif entry["name"] in available:
            entry["state"], entry["reason"] = "available", None
        elif entry["name"] in impl.BLOCKED:
            entry["state"], entry["reason"] = "unimplemented", impl.BLOCKED[entry["name"]]
        else:
            entry["state"] = "unimplemented"
            entry["reason"] = CATEGORY_REASON.get(
                entry["category"], "no implementation in this build's zoo"
            )
    return entries


def counts(entries: List[Dict[str, Any]]) -> Dict[str, int]:
    out = {"scored": 0, "available": 0, "unimplemented": 0}
    for entry in entries:
        out[entry["state"]] = out.get(entry["state"], 0) + 1
    return out


if __name__ == "__main__":
    rows = load_catalog()
    print(len(rows), counts(rows))
    for category in sorted({row["category"] for row in rows}):
        print(f"{category:52s} {sum(1 for r in rows if r['category'] == category):3d}")
