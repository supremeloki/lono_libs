"""Pre-compute the two bundled runs so the wizard opens without waiting.

python precompute.py            # both datasets, full 1,000 slots
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import engine
import pandas as pd
from zoo import build_zoo

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
RUNS.mkdir(exist_ok=True)
ZOO = build_zoo()


def run(dataset_name: str, frame: pd.DataFrame, target: str, slug: str) -> None:
    raw = frame.to_csv(index=False).encode("utf-8")
    described = engine.describe_bytes(raw, dataset_name)
    prepared = engine.prepare(frame, target)
    started = time.time()
    done = {"value": 0}

    def progress(done_count: int, total: int) -> None:
        if done_count - done["value"] >= 50:
            done["value"] = done_count
            print(f"  {done_count}/{total}", flush=True)

    results = engine.run_zoo(ZOO, prepared, progress=progress, workers=6)
    payload = {
        "id": slug,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "dataset": {
            "id": described.id,
            "name": described.name,
            "sha256": described.sha256,
            "rows": described.rows,
            "features": described.features,
            "candidates": described.candidates,
            "preview": described.preview,
            "missing": described.missing,
            "numericFeatures": len(described.features),
        },
        "target": target,
        "prepared": {
            k: v for k, v in prepared.items() if not isinstance(v, list) and not hasattr(v, "shape")
        },
        "metrics": engine.METRICS,
        "combine_keys": engine.COMBINE_KEYS,
        "schemes": engine.SCHEMES,
        "results": results,
        "seconds": round(time.time() - started, 1),
        "zoo_size": len(ZOO),
    }
    (RUNS / f"{slug}.json").write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"{slug}: {len(results)} slots in {payload['seconds']}s -> runs/{slug}.json", flush=True)


if __name__ == "__main__":
    import sys

    wanted = set(sys.argv[1:]) or {"synthetic", "pima"}
    if "synthetic" in wanted:
        run("Notebook synthetic · randn(1000, 5)", engine.synthetic_frame(), "target", "synthetic")
    if "pima" in wanted:
        pima = pd.read_csv(ROOT / "data" / "diabetes.csv")
        run("Pima diabetes (1).csv · 768 × 9", pima, "Outcome", "pima")
