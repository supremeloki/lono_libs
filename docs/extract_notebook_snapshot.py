"""Extract a verifiable snapshot of the source notebook.

The dashboard must not quote numbers that nobody can trace.  This script reads
``Lono.ipynb`` once, records its hash, the cell map, the section table, the
stored winners and the weighting schemes, and writes a small JSON file that the
dashboard builder consumes.

The notebook itself is never copied into the repository.

Usage:

    python docs/extract_notebook_snapshot.py --notebook path/to/Lono.ipynb
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "docs" / "notebook_snapshot.json"


def _cell_source(cell: Dict[str, Any]) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


def _cell_text(cell: Dict[str, Any]) -> str:
    parts: List[str] = []
    for output in cell.get("outputs", []):
        text = output.get("text")
        if isinstance(text, list):
            text = "".join(text)
        if not text and "data" in output:
            plain = output["data"].get("text/plain")
            if isinstance(plain, list):
                plain = "".join(plain)
            text = plain
        if text:
            parts.append(str(text))
    return "\n".join(parts)


def _literal_dict(source: str, anchor: str) -> Optional[Dict[str, Any]]:
    start = source.find(anchor)
    if start < 0:
        return None
    brace = source.find("{", start)
    depth = 0
    for index in range(brace, len(source)):
        char = source[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                block = source[brace : index + 1]
                return ast.literal_eval(block)
    return None


def _model_names(source: str, anchor: str) -> List[str]:
    block = re.search(anchor + r" = \{(.*?)\n    \}", source, re.S)
    if not block:
        return []
    return re.findall(r'^\s+"([A-Za-z]+)":', block.group(1), re.M)


def _winner(text: str) -> Dict[str, Optional[str]]:
    model = re.search(r"Model:\s*([A-Za-z0-9_]+)(?:\s*\(([A-Za-z]+)\))?", text)
    score = re.search(r"Testing [^:\n]+:\s*(-?\d+\.\d+)", text)
    if not score:
        score = re.search(r"Testing Score:\s*(-?\d+\.\d+)", text)
    return {
        "model": model.group(1) if model else None,
        "family": model.group(2) if model and model.group(2) else None,
        "score": score.group(1) if score else None,
    }


def build_snapshot(path: Path) -> Dict[str, Any]:
    raw = path.read_bytes()
    notebook = json.loads(raw.decode("utf-8"))
    cells = notebook["cells"]

    md = {
        index: _cell_source(cell).strip()
        for index, cell in enumerate(cells)
        if cell["cell_type"] == "markdown"
    }
    code = [index for index, cell in enumerate(cells) if cell["cell_type"] == "code"]

    sections: List[Dict[str, Any]] = []
    for index, title in sorted(md.items()):
        match = re.match(r"^(\d+)\s*[.)]\s*(.+)$", title.splitlines()[0].strip())
        if not match:
            continue
        number = int(match.group(1))
        name = match.group(2).strip()
        code_index = index + 1
        if code_index not in code:
            continue
        source = _cell_source(cells[code_index])
        text = _cell_text(cells[code_index])
        computed = re.findall(r"score_after = (.+)", source)
        loops = len(re.findall(r"for name, model in models_", source))
        sections.append(
            {
                "n": number,
                "title": title.splitlines()[0].strip(),
                "metric": name,
                "cell": code_index,
                "computed": computed[-1].strip() if computed else None,
                "loops": loops,
                "has_output": bool(text.strip()),
                "stored": _winner(text),
            }
        )
    sections.sort(key=lambda item: item["n"])

    cell4 = _cell_source(cells[4])
    cell41 = _cell_source(cells[41])
    balanced = _literal_dict(cell41, "self.weights =")
    schemes_raw = _literal_dict(
        cell41.replace("self.weights", repr(balanced)), "self.weight_schemes ="
    )
    replay_text = _cell_text(cells[41])
    replay: Dict[str, Any] = {"best_per_metric": {}, "best_per_scheme": {}, "overall": {}}
    for line in replay_text.splitlines():
        match = re.match(
            r"^\s*([A-Za-z0-9_]+)\s*\|\s*Model:\s*([A-Za-z0-9_]+)\s*\|\s*Score:\s*(-?\d+\.\d+)",
            line,
        )
        if not match:
            continue
        label, model, score = match.groups()
        scheme_names = set(schemes_raw or {})
        bucket = "best_per_scheme" if label in scheme_names else "best_per_metric"
        replay[bucket][label] = {"model": model, "score": float(score)}
    overall = re.search(
        r"Overall Best Model:\s*=+\s*Model:\s*([A-Za-z0-9_]+)\s*Average Score:\s*(-?\d+\.\d+)",
        replay_text,
    )
    if overall:
        replay["overall"] = {
            "model": overall.group(1),
            "mean_score": float(overall.group(2)),
        }

    return {
        "source": {
            "name": path.name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
            "cells": len(cells),
            "code_cells": len(code),
            "markdown_cells": len(md),
        },
        "models": {
            "classifiers": _model_names(cell4, "models_classification"),
            "regressors": _model_names(cell4, "models_regression"),
            "section17": sorted(re.findall(r"'([A-Za-z]+)':", _literal_section17(cell41))),
        },
        "schemes": {
            "names": list(schemes_raw) if schemes_raw else [],
            "weights": schemes_raw or {},
        },
        "sections": sections,
        "replay": replay,
    }


def _literal_section17(source: str) -> str:
    match = re.search(r"models = \{(.*?)\n    \}", source, re.S)
    return match.group(1) if match else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--notebook", default=r"C:\Users\Notebook\Downloads\Lono.ipynb")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    snapshot = build_snapshot(Path(args.notebook))
    out = Path(args.out)
    out.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{out} : {snapshot['source']['cells']} cells, "
        f"{len(snapshot['models']['regressors'])} regressors, "
        f"{len(snapshot['models']['classifiers'])} classifiers, "
        f"{len(snapshot['schemes']['names'])} schemes, "
        f"{len(snapshot['sections'])} sections"
    )
    print("sha256", snapshot["source"]["sha256"])


if __name__ == "__main__":
    main()
