"""Local server for the LONO step wizard.

Run from this folder::

    python server.py

Then open http://127.0.0.1:8765 .  Nothing leaves the machine: the page, the
datasets and every score are served from here.
"""

from __future__ import annotations

import json
import os
import threading
import time
import traceback
import uuid
import warnings
from pathlib import Path
from typing import Any, Dict

import engine
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from zoo import build_zoo, catalog_names

warnings.filterwarnings("ignore")
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
RUNS = ROOT / "runs"
DATA = ROOT / "data"
# The same module runs as a local server and as a read-only serverless function.
for _folder in (RUNS, DATA):
    try:
        _folder.mkdir(exist_ok=True)
    except OSError:
        pass

app = Flask(__name__, static_folder=str(STATIC), static_url_path="/static")

DATASETS: Dict[str, Dict[str, Any]] = {}
JOBS: Dict[str, Dict[str, Any]] = {}
ZOO = build_zoo()


def _register(name: str, frame: pd.DataFrame, bundled: bool = False) -> Dict[str, Any]:
    raw = frame.to_csv(index=False).encode("utf-8")
    described = engine.describe_bytes(raw, name)
    DATASETS[described.id] = {
        "dataset": described,
        "frame": frame,
        "bundled": bundled,
    }
    return _summary(described)


def _summary(described: engine.Dataset) -> Dict[str, Any]:
    return {
        "id": described.id,
        "name": described.name,
        "sha256": described.sha256,
        "rows": described.rows,
        "features": described.features,
        "candidates": described.candidates,
        "preview": described.preview,
        "missing": described.missing,
        "numericFeatures": len(described.features),
    }


def _bundled() -> None:
    synthetic = engine.synthetic_frame()
    _register("Notebook synthetic · randn(1000, 5)", synthetic, bundled=True)


def _job(job_id: str, dataset_id: str, target: str, limit: int) -> None:
    job = JOBS[job_id]
    try:
        entry = DATASETS[dataset_id]
        job["phase"] = "preparing"
        prepared = engine.prepare(entry["frame"], target)
        job["prepared"] = {k: v for k, v in prepared.items() if not isinstance(v, np.ndarray)}
        entries = ZOO if limit >= 1000 else ZOO[:limit]
        job["total"] = len(entries)
        job["phase"] = "fitting"

        def progress(done: int, total: int) -> None:
            job["done"] = done
            job["total"] = total

        started = time.time()
        results = engine.run_zoo(entries, prepared, progress=progress, workers=6)
        elapsed = round(time.time() - started, 1)
        payload = {
            "id": job_id,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "dataset": _summary(entry["dataset"]),
            "target": target,
            "prepared": job["prepared"],
            "metrics": engine.METRICS,
            "combine_keys": engine.COMBINE_KEYS,
            "schemes": engine.SCHEMES,
            "results": results,
            "seconds": elapsed,
            "zoo_size": len(ZOO),
        }
        (RUNS / f"{job_id}.json").write_text(
            json.dumps(payload, separators=(",", ":")), encoding="utf-8"
        )
        job["phase"] = "done"
        job["result"] = payload
        job["seconds"] = elapsed
    except Exception as exc:  # noqa: BLE001
        job["phase"] = "failed"
        job["error"] = f"{type(exc).__name__}: {exc}"
        job["trace"] = traceback.format_exc()[-1200:]


@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/api/health")
def health():
    return jsonify({"ok": True, "zoo": len(ZOO)})


@app.get("/api/bundled")
def bundled():
    return jsonify(
        {"datasets": [_summary(v["dataset"]) for v in DATASETS.values() if v["bundled"]]}
    )


@app.post("/api/dataset")
def dataset():
    if "file" in request.files:
        upload = request.files["file"]
        raw = upload.read()
        name = upload.filename or "upload.csv"
    else:
        body = request.get_json(silent=True) or {}
        raw = (body.get("csv") or "").encode("utf-8")
        name = body.get("name") or "pasted.csv"
    try:
        described = engine.describe_bytes(raw, name)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 400
    DATASETS[described.id] = {
        "dataset": described,
        "frame": described.frame,
        "bundled": False,
    }
    return jsonify(_summary(described))


def _last_numeric_column(frame):
    """The column the wizard would pick when the caller names no target."""
    numeric = list(frame.select_dtypes(include=["number"]).columns)
    return numeric[-1] if numeric else None


@app.post("/api/preview")
def preview():
    body = request.get_json(force=True)
    target = body.get("target")
    raw = (body.get("csv") or "").encode("utf-8")
    try:
        if raw:
            frame = engine.describe_bytes(raw, "table.csv").frame
        else:
            entry = DATASETS.get(body.get("datasetId"))
            if not entry:
                return jsonify({"error": "unknown dataset"}), 404
            frame = entry["frame"]
        if target is None:
            # Same rule the wizard uses: fit the last numeric column, and say
            # which one it was instead of "None is not a numeric column".
            target = _last_numeric_column(frame)
            if target is None:
                return jsonify({"error": "this table has no numeric column to fit"}), 400
        prepared = engine.prepare(frame, target)
        prepared["target"] = target
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 400
    return jsonify({k: v for k, v in prepared.items() if not isinstance(v, np.ndarray)})


@app.get("/api/meta")
def meta():
    """Everything the browser needs to score a batch, and nothing about a dataset."""
    return jsonify(
        {
            "zoo": len(ZOO),
            "metrics": engine.METRICS,
            "combine_keys": engine.COMBINE_KEYS,
            "schemes": engine.SCHEMES,
        }
    )


@app.post("/api/fit")
def fit():
    """Stateless batch: fit ``ZOO[offset:offset+limit]`` for one table.

    The wizard calls this in parallel batches, so nothing here depends on an
    earlier request having run in the same process.
    """
    body = request.get_json(force=True)
    raw = (body.get("csv") or "").encode("utf-8")
    if not raw:
        return jsonify({"error": "no csv in the request"}), 400
    target = body.get("target")
    offset = max(0, int(body.get("offset") or 0))
    limit = max(1, min(100, int(body.get("limit") or 25)))
    try:
        described = engine.describe_bytes(raw, "table.csv")
        prepared = engine.prepare(described.frame, target)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 400
    results = engine.run_zoo(ZOO[offset : offset + limit], prepared, workers=6)
    return jsonify({"results": results, "total": len(ZOO)})


@app.post("/api/run")
def run():
    body = request.get_json(force=True)
    dataset_id = body.get("datasetId")
    target = body.get("target")
    limit = int(body.get("limit") or 1000)
    if dataset_id not in DATASETS:
        return jsonify({"error": "unknown dataset"}), 404
    job_id = "run_" + uuid.uuid4().hex[:10]
    JOBS[job_id] = {
        "id": job_id,
        "phase": "queued",
        "done": 0,
        "total": limit,
        "started": time.time(),
    }
    thread = threading.Thread(target=_job, args=(job_id, dataset_id, target, limit), daemon=True)
    thread.start()
    return jsonify({"jobId": job_id})


@app.get("/api/job/<job_id>")
def job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        return jsonify({"error": "unknown job"}), 404
    payload = {
        "id": job["id"],
        "phase": job["phase"],
        "done": job.get("done", 0),
        "total": job.get("total", 0),
        "seconds": job.get("seconds"),
        "error": job.get("error"),
        "prepared": job.get("prepared"),
    }
    if job["phase"] == "done":
        payload["result"] = job["result"]
    return jsonify(payload)


@app.get("/api/catalog")
def catalog_endpoint():
    """The 1,000-algorithm list, with what this repository can fit today.

    ``scored``        the run on disk contains this algorithm.
    ``available``     an implementation exists in the zoo but no slot of this run
                      used it.
    ``unimplemented`` nothing here fits it yet.  No per-name verdict travels
                      with it: the reason is a maintainer note, not a label for
                      the page.

    ``reason`` is stripped from the payload for that last reason; it stays in
    the build so a maintainer can read what a name would need.
    """
    import catalog as catalog_module

    slug = request.args.get("run")
    scored = set()
    if slug:
        path = RUNS / f"{slug}.json"
        if not path.exists():
            # A serverless copy carries the run under data/, not runs/.
            path = DATA / f"{slug}.json"
        if not path.exists():
            return jsonify({"error": "unknown run"}), 404
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload["results"]:
            if not row.get("error"):
                scored.add(row.get("catalog") or row["algorithm"])
    available = set()
    for name in ("regression", "classification"):
        available.update(catalog_names().get(name, []))
    entries = catalog_module.catalogue_with_states(scored, available)
    public = [{k: v for k, v in entry.items() if k != "reason"} for entry in entries]
    listed = {entry["name"] for entry in public}
    return jsonify(
        {
            "entries": public,
            "counts": catalog_module.counts(entries),
            "scored": sorted(scored),
            "unlisted": sorted(scored - listed),
        }
    )


@app.get("/api/run/<job_id>.json")
def run_file(job_id: str):
    return send_from_directory(RUNS, f"{job_id}.json")


def main() -> None:
    _bundled()
    print(f"zoo: {len(ZOO)} configurations")
    for summary in (_summary(v["dataset"]) for v in DATASETS.values()):
        print(
            f"dataset: {summary['id']}  {summary['rows']} x {summary['numericFeatures']}  {summary['name']}"
        )
    port = int(os.environ.get("PORT", "8765"))
    app.run(host="127.0.0.1", port=port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
