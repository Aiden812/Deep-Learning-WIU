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
  <job>/kept/<method>/          the build made with the other method, see put_aside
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
    return d if d.parent == config.JOBS_ROOT.resolve() and d.is_dir() and not discarded(d) else None


# Two marker files, so that setting one can't be undone by the worker rewriting meta.json meanwhile.
KEEP, DISCARD = "KEEP", "DISCARD"


def pin(job_id: str) -> bool:
    """Keeps a job until it is discarded: someone saved the result it belongs to."""
    d = job_dir(job_id)
    if d is None:
        return False
    (d / KEEP).touch()
    return True


def discarded(d: Path) -> bool:
    return (d / DISCARD).exists()


def discard(job_id: str) -> None:
    """Deletes a job. One that is queued or running disappears at once, and the worker removes its
    files as soon as the current stage ends."""
    d = job_dir(job_id)
    if d is None:
        return
    (d / DISCARD).touch()
    if read_meta(d).get("status") not in ("queued", "running"):
        remove(d)


def remove(d: Path) -> None:
    shutil.rmtree(d, ignore_errors=True)
    if d.exists():  # a file was open: stay hidden, and the next clean-up finishes it
        (d / DISCARD).touch()


def slim(d: Path) -> None:
    """Leaves a finished job with only what the viewer and the status need."""
    for p in d.iterdir():
        if p.is_dir() and p.name != "out":
            shutil.rmtree(p, ignore_errors=True)
        elif p.is_file() and p.name not in ("meta.json", "progress.json", KEEP):
            p.unlink(missing_ok=True)
    for p in (d / "out").iterdir():
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.name not in ("mesh.glb", "model.ply", "points.ply") and p.suffix != ".json":
            p.unlink(missing_ok=True)


# ---------- the fast and the thorough build of one upload ----------
# A job shows one of them. The other, if it was built too, waits in kept/<method>/.

METHODS = ("fast", "detailed")
_OF_BUILD = ("fast", "pipeline", "stage", "started_at", "finished_at")   # what meta.json says about one build


def method(meta: dict) -> str:
    return "preview" if meta.get("mode") == "preview" else "fast" if meta.get("fast") else "detailed"


def methods(d: Path, meta: dict) -> dict:
    """For the switch between them: which one is shown, which are ready, and whether the upload is
    still here to build from."""
    ready = {m for m in METHODS if (d / "kept" / m / "meta.json").is_file()}
    if meta.get("status") == "done":
        ready.add(method(meta))
    return {"current": method(meta), "ready": sorted(ready),
            "can_build": (d / "video.mp4").is_file() or (d / "arkit").is_dir()}


def put_aside(d: Path) -> None:
    """Keeps the finished build, so that switching back to it is instant."""
    meta = read_meta(d)
    if meta.get("status") != "done" or method(meta) not in METHODS:
        return
    to = d / "kept" / method(meta)
    shutil.rmtree(to, ignore_errors=True)
    to.mkdir(parents=True)
    (d / "out").rename(to / "out")
    if (d / "progress.json").is_file():
        (d / "progress.json").replace(to / "progress.json")
    _atomic(to / "meta.json", json.dumps({k: meta.get(k) for k in _OF_BUILD}))     # last: it marks it complete


def bring_back(d: Path, name: str) -> bool:
    """Shows a build that was put aside. False when there is none."""
    kept = d / "kept" / name
    if not (kept / "meta.json").is_file():
        return False
    meta = json.loads((kept / "meta.json").read_text(encoding="utf-8"))
    shutil.rmtree(d / "out", ignore_errors=True)
    (kept / "out").rename(d / "out")
    if (kept / "progress.json").is_file():
        (kept / "progress.json").replace(d / "progress.json")
    write_meta(d, status="done", mode="detailed", error=None, fallback_reason=None, **meta)
    shutil.rmtree(kept, ignore_errors=True)
    return True


def reset(d: Path) -> None:
    """Back to just the upload, to build it again under the same id."""
    for p in d.iterdir():
        if p.name in ("video.mp4", "arkit", "meta.json", "kept", KEEP):
            continue
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
    (d / "frames").mkdir(exist_ok=True)
    (d / "out" / "depth").mkdir(parents=True, exist_ok=True)
    (d / "logs").mkdir(exist_ok=True)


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
    out["methods"] = methods(job_dir, meta) if config.surface_ready() else None
    res = read_result(job_dir)
    if res is not None:
        out["result"] = res
    if meta.get("started_at"):
        out["elapsed_s"] = round((meta.get("finished_at") or time.time()) - meta["started_at"], 1)
    return out


def gc_jobs(keep: int | None = None) -> int:
    """Drop the oldest finished jobs beyond the newest `keep` (running jobs are kept). Pinned jobs
    don't count and are never dropped, only slimmed down once they are that old themselves."""
    keep = config.KEEP_JOBS if keep is None else keep
    if not config.JOBS_ROOT.is_dir():
        return 0
    jobs, pinned = [], []
    for d in config.JOBS_ROOT.iterdir():
        if not d.is_dir():
            continue
        meta = read_meta(d)
        if meta.get("status") in ("running", "queued"):
            continue
        if discarded(d):
            remove(d)
            continue
        (pinned if (d / KEEP).exists() else jobs).append((meta.get("queued_at") or d.stat().st_mtime, d, meta.get("status")))
    jobs.sort(key=lambda j: j[0], reverse=True)
    pinned.sort(key=lambda j: j[0], reverse=True)
    for _, d, status_ in pinned[keep:]:
        if status_ == "done":  # a failed one still needs its video, to try again
            slim(d)
    dropped = 0
    for _, d, _status in jobs[keep:]:
        shutil.rmtree(d, ignore_errors=True)
        dropped += 1
    return dropped


def _atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
