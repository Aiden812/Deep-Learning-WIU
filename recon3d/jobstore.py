"""On-disk job store: data/recon/<id>/ with meta.json + progress.json + stage artifacts.

Stages communicate through the job directory only (files listed in colmap_io's docstring and
below); the orchestrator reads meta/progress to answer /api/recon/{id}/status.

  <job>/video.mp4               the uploaded capture
  <job>/arkit/                  extracted LiDAR bundle (manifest.jsonl, frames, depth)
  <job>/frames/NNNN.jpg         frames chosen for SfM + training (capture order)
  <job>/frames_manifest.json    {width, height, backend, frames: [{i, secs, file, blur?, pose?...}]}
  <job>/detect_boxes.json       {frames: [{i, file, boxes: [...detector dicts...]}]}
  <job>/out/cameras.json out/points.ply out/colmap/
  <job>/out/model.ply out/depth/NNNN.npy out/metrics.json
  <job>/out/boxes.json out/result.json
  <job>/logs/<stage>.log        full stdout/stderr of each stage subprocess
"""
from __future__ import annotations

import json
import shutil
import time
import uuid
from pathlib import Path

from . import config


def new_job() -> Path:
    jid = uuid.uuid4().hex[:12]
    d = config.JOBS_ROOT / jid
    (d / "frames").mkdir(parents=True)
    (d / "out" / "depth").mkdir(parents=True)
    (d / "logs").mkdir()
    write_meta(d, id=jid, status="queued", stage=None, queued_at=time.time())
    return d


def job_dir(job_id: str) -> Path | None:
    d = (config.JOBS_ROOT / job_id).resolve()
    return d if d.parent == config.JOBS_ROOT.resolve() and d.is_dir() else None


def write_meta(job_dir: Path, **kw) -> dict:
    p = job_dir / "meta.json"
    meta = {}
    if p.exists():
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            meta = {}
    meta.update(kw)
    _atomic(p, json.dumps(meta, indent=1))
    return meta


def read_meta(job_dir: Path) -> dict:
    try:
        return json.loads((job_dir / "meta.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def write_progress(job_dir: Path, stage: str, done: float, total: float | None,
                   message: str = "", state: str = "running") -> None:
    """Per-stage ledger in progress.json: every stage gets an entry that survives later
    stages, so /status can draw a full workflow stepper (pending/running/done/skipped/
    failed + live done/total). Legacy keys (stage/done/total/message) are kept: the
    current stage is also the last one written."""
    prev: dict = {}
    try:
        prev = json.loads((job_dir / "progress.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        prev = {}
    stages = prev.get("stages") or {}
    entry = dict(stages.get(stage) or {})
    entry.update({"state": state, "done": done, "total": total,
                  "message": message, "ts": time.time()})
    stages[stage] = entry
    _atomic(job_dir / "progress.json", json.dumps(
        {"stage": stage, "done": done, "total": total, "message": message,
         "stages": stages, "ts": time.time()}))


def read_progress(job_dir: Path) -> dict | None:
    try:
        return json.loads((job_dir / "progress.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def read_result(job_dir: Path) -> dict | None:
    try:
        return json.loads((job_dir / "out" / "result.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def status(job_dir: Path) -> dict:
    """Everything the status endpoint returns (meta + live progress + result)."""
    meta = read_meta(job_dir)
    out = {k: v for k, v in meta.items() if k != "private"}
    prog = read_progress(job_dir)
    if prog and meta.get("status") == "running":
        out["progress"] = prog
    res = read_result(job_dir)
    if res is not None:
        out["result"] = res
    if meta.get("started_at"):
        out["elapsed_s"] = round((meta.get("finished_at") or time.time()) - meta["started_at"], 1)
    return out


def gc_jobs(keep: int | None = None) -> int:
    """Drop the oldest finished jobs beyond the newest `keep` (running jobs are kept)."""
    keep = config.KEEP_JOBS if keep is None else keep
    if not config.JOBS_ROOT.is_dir():
        return 0
    jobs = []
    for d in config.JOBS_ROOT.iterdir():
        if not d.is_dir():
            continue
        meta = read_meta(d)
        if meta.get("status") in ("running", "queued"):
            continue
        jobs.append((meta.get("queued_at") or d.stat().st_mtime, d))
    jobs.sort(reverse=True)
    dropped = 0
    for _, d in jobs[keep:]:
        shutil.rmtree(d, ignore_errors=True)
        dropped += 1
    return dropped


def _atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
