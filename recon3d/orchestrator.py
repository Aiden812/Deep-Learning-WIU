"""One worker thread runs jobs; each stage is a subprocess so a CUDA/COLMAP crash can't
take the screening server down (and stages may live in different interpreters).

Stage protocol:  python -m recon3d.stage_<name> --job <job dir>
  * prints progress by writing progress.json through jobstore.write_progress
  * exits 0 on success; on failure exits non-zero, last stderr line starting with
    "ERROR:" becomes meta.error
  * stage_detect runs in the *server* interpreter (it imports the trained detector);
    the others run in config.RECON_PY (the recon venv with gsplat/pycolmap)
"""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from . import config, jobstore

# (stage, module, interpreter: "recon" | "server", soft, enabled)
# soft=True: a failure logs 'skipped' and the job continues (V2 extras must never
# kill the classic splat pipeline); enabled is a callable checked at run time.
def _spir() -> bool:
    return config.SPIRULA_EXE.exists()


STAGES = [
    ("extract", "recon3d.stage_extract", "recon", False, None),
    ("detect", "recon3d.stage_detect", "server", False, None),
    ("poses", "recon3d.stage_poses", "recon", False, None),
    ("mask", "recon3d.stage_mask", "recon", True,
     lambda: config.MASK_STAGE and _spir()),
    ("geometry", "recon3d.stage_geometry", "recon", True,
     lambda: config.GEOMETRY_STAGE and _spir()),
    ("train", "recon3d.stage_train", "recon", False, None),
    ("mesh", "recon3d.stage_mesh", "recon", True,
     lambda: config.MESH_STAGE and _spir()),
    ("lift", "recon3d.stage_lift", "recon", False, None),
]

# With the surface pipeline installed (config.surface_ready) one stage replaces the splat ones.
SURFACE_STAGES = [STAGES[0], STAGES[1], STAGES[2],
                  ("surface", "recon3d.stage_surface", "recon", False, None), STAGES[-1]]
SURFACE_WEIGHTS = {"extract": 0.04, "detect": 0.06, "poses": 0.45, "surface": 0.42, "lift": 0.03}

# The fast build: one process does all of these but the detector, which runs next to it.
FAST_STAGES = SURFACE_STAGES
FAST_WEIGHTS = {"extract": 0.08, "detect": 0.05, "poses": 0.32, "surface": 0.5, "lift": 0.05}

# Rough wall-clock share of a full run — the demo page multiplies each stage's
# fraction by these to render an honest overall progress bar. Skipped stages count
# as complete (their share shrinks the remaining ones implicitly).
STAGE_WEIGHTS = {"extract": 0.03, "detect": 0.04, "poses": 0.14, "mask": 0.04,
                 "geometry": 0.08, "train": 0.51, "mesh": 0.16, "lift": 0.04}


PREVIEW_STAGES = [STAGES[0], STAGES[2],
                  ("preview", "recon3d.stage_preview", "recon", False, None)]
PREVIEW_WEIGHTS = {"extract": 0.10, "poses": 0.87, "preview": 0.03}


def _plan(job_dir: Path):
    # Existing jobs predate mode selection; their ledger and fitted artifacts stay valid.
    meta = jobstore.read_meta(job_dir)
    if meta.get("mode") == "preview":
        return PREVIEW_STAGES, PREVIEW_WEIGHTS
    pipeline = meta.get("pipeline")   # set when the job starts, so its checklist never changes
    if pipeline is None:
        pipeline = pipeline_for(meta) if meta.get("status") in (None, "queued") else "splat"
    if pipeline == "fast":
        return FAST_STAGES, FAST_WEIGHTS
    return (SURFACE_STAGES, SURFACE_WEIGHTS) if pipeline == "surface" else (STAGES, STAGE_WEIGHTS)


def pipeline_for(meta: dict) -> str:
    if not config.surface_ready():
        return "splat"
    return "fast" if meta.get("fast") else "surface"


def _infer_recs(job_dir: Path) -> dict:
    """Jobs saved before the per-stage ledger existed: guess stage states from artifacts
    so the demo page can replay a finished job's checklist instead of showing all-pending."""
    out = job_dir / "out"
    art = {
        "extract": [job_dir / "frames_manifest.json"],
        "detect": [job_dir / "detect_boxes.json"],
        "poses": [out / "cameras.json"],
        "mask": [out / "brush_data" / "masks"],
        "geometry": [out / "brush_data" / "depths"],
        "train": [out / "model.ply"],
        "mesh": [out / "mesh.glb"],
        "surface": [out / "mesh.glb"],
        "lift": [out / "result.json"],
    }
    finished = jobstore.read_meta(job_dir).get("status") == "done"
    recs = {}
    for k, paths in art.items():
        hit = any(p.is_dir() and any(p.iterdir()) if p.is_dir() else p.exists()
                  for p in paths)
        if hit:
            recs[k] = {"state": "done", "done": 1, "total": 1, "message": ""}
        elif finished and k in ("mask", "geometry", "mesh"):
            recs[k] = {"state": "skipped", "done": 0, "total": None, "message": ""}
    return recs


def stage_view(job_dir) -> tuple[list, float]:
    """Ordered per-stage workflow view for the status endpoint:
    [{key,state,done,total,message}] + overall 0..100 (weight-weighted)."""
    prog = jobstore.read_progress(job_dir) or {}
    recs = prog.get("stages") or _infer_recs(Path(job_dir))
    out, overall = [], 0.0
    stages, weights = _plan(Path(job_dir))
    for name, _mod, _interp, _soft, _en in stages:
        r = dict(recs.get(name) or {"state": "pending", "done": 0, "total": None,
                                    "message": ""})
        st = r.get("state", "pending")
        frac = 1.0 if st in ("done", "skipped") else (
            min(1.0, max(0.0, (r.get("done") or 0) / r["total"]))
            if r.get("total") else 0.0)
        overall += weights[name] * frac / sum(weights.values())
        out.append({"key": name, "state": st, "done": r.get("done"),
                    "total": r.get("total"), "message": r.get("message") or ""})
    return out, round(overall * 100, 1)

_queue: "queue.Queue[Path]" = queue.Queue()
_worker: threading.Thread | None = None
_worker_lock = threading.Lock()


def enqueue(job_dir: Path) -> None:
    jobstore.write_meta(job_dir, status="queued", stage=None,
                        error=None, fallback_reason=None, started_at=None, finished_at=None)
    _queue.put(Path(job_dir))


def start_worker() -> None:
    """Idempotent; called from the server's startup hook."""
    global _worker
    with _worker_lock:
        if _worker is not None and _worker.is_alive():
            return
        _worker = threading.Thread(target=_loop, name="recon3d-worker", daemon=True)
        _worker.start()


_recovered = False


def fail_interrupted() -> None:
    """Jobs die with the server that ran them. Say so once per process, before any new job, or
    their status would read "running" for ever."""
    global _recovered
    if _recovered:  # attach() runs once per app, and again on a live reload with jobs still going
        return
    _recovered = True
    if not config.JOBS_ROOT.is_dir():
        return
    for d in config.JOBS_ROOT.iterdir():
        if d.is_dir() and jobstore.discarded(d):
            jobstore.remove(d)
        elif d.is_dir() and jobstore.read_meta(d).get("status") in ("queued", "running"):
            reason = "interrupted: the server restarted before this was finished"
            jobstore.write_meta(d, status="failed", error=reason, fallback_reason=reason, finished_at=time.time())


def _setup() -> str | None:
    """What compiled kernels belong to: the card, its driver and both PyTorch versions."""
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        torches = [subprocess.run([py, "-c", "from importlib.metadata import version; print(version('torch'))"],
                                  capture_output=True, text=True, timeout=60).stdout.strip()
                   for py in (config.RECON_PY, sys.executable)]
    except (OSError, subprocess.SubprocessError):
        return None
    return " | ".join([gpu, *torches, *config.FAST.values()]) if gpu and all(torches) else None


def _stored() -> int:
    """Bytes in the kernel cache, without its index, which changes on every use."""
    return sum(p.stat().st_size for p in config.CUDA_CACHE.rglob("*")
               if p.is_file() and p.name not in ("index", "warmed.txt"))


def warm() -> bool:
    """Fills the kernel cache (see warm_up.py) unless that was done for this setup. False when a
    job came in and took over; the worker then calls it again later."""
    setup, mark = _setup() if config.surface_ready() else None, config.CUDA_CACHE / "warmed.txt"
    if setup is None or (mark.is_file() and mark.read_text(encoding="utf-8") == setup):
        return True
    print("recon3d: preparing the graphics card for fast 3D views (once, takes a few minutes)", flush=True)
    env = _env(None) | config.FAST
    for part, py in (("build", config.RECON_PY), ("detect", sys.executable)):
        for _ in range(20):
            before, grew = _stored(), time.time()
            size = before
            with open(config.CUDA_CACHE.parent / f"warm-{part}.log", "wb") as log:
                p = subprocess.Popen([py, "-m", "recon3d.warm_up", "--part", part], cwd=str(config.REPO), env=env,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                while p.poll() is None:
                    job, now = not _queue.empty(), _stored()
                    if now != size:
                        size, grew = now, time.time()
                    # The driver stores about 200 MB per process and then no more: start the next one
                    full = size - before > 150e6 and time.time() - grew > 5
                    if job or full:
                        p.kill()
                        p.wait()
                        if job:
                            return False
                        break
                    time.sleep(0.2)
                else:
                    if p.returncode:
                        raise RuntimeError(f"{part} exited with code {p.returncode}, see {log.name}")
                    if _stored() == before:
                        break
    mark.write_text(setup, encoding="utf-8")
    print("recon3d: ready for fast 3D views", flush=True)
    return True


def _loop() -> None:
    warmed = not config.WARM_UP
    while True:
        if not warmed and _queue.empty():
            try:
                warmed = warm()
            except Exception as e:  # noqa: BLE001  builds work without it, just slower at first
                print(f"recon3d: warm-up skipped ({type(e).__name__}: {e})")
                warmed = True
        job_dir = _queue.get()
        try:
            if not jobstore.discarded(job_dir):
                run_job(job_dir)
        except Exception:
            jobstore.write_meta(job_dir, status="failed", error="orchestrator: " +
                                traceback.format_exc(limit=3).replace("\n", " | "),
                                finished_at=time.time())
        finally:
            try:
                if jobstore.discarded(job_dir):
                    jobstore.remove(job_dir)
                jobstore.gc_jobs()
            except OSError:
                pass


def run_job(job_dir: Path) -> None:
    jobstore.write_meta(job_dir, status="running", started_at=time.time(),
                        error=None, fallback_reason=None,
                        pipeline=pipeline_for(jobstore.read_meta(job_dir)))
    deadline = time.time() + config.JOB_TIMEOUT
    stages, _ = _plan(job_dir)
    if stages is FAST_STAGES and jobstore.read_meta(job_dir).get("pipeline") == "fast":
        stage, reason = _run_fast(job_dir, config.JOB_TIMEOUT)
        if reason:
            _fail(job_dir, stage, reason)
            return
        stages = []
        name = "lift"
    for name, module, interp, soft, enabled in stages:
        if jobstore.discarded(job_dir):
            return
        if enabled is not None and not enabled():
            jobstore.write_progress(job_dir, name, 1, 1, "skipped: disabled", state="skipped")
            continue
        if time.time() > deadline:
            _fail(job_dir, name, "timeout")
            return
        code, err = _run_stage(job_dir, name, module, interp,
                               timeout=max(30.0, deadline - time.time()))
        if code != 0:
            reason = err or f"{name} exited with code {code}"
            if soft:
                jobstore.write_progress(job_dir, name, 1, 1, "skipped: " + reason[:200],
                                        state="skipped")
                continue
            _fail(job_dir, name, reason)
            return
        jobstore.write_progress(job_dir, name, 1, 1, "done", state="done")
    result = jobstore.read_result(job_dir)
    if result is None:
        _fail(job_dir, name, f"{name} produced no result.json")
        return
    jobstore.write_meta(job_dir, status="done", stage=name, finished_at=time.time())


def _fail(job_dir: Path, stage: str, reason: str) -> None:
    jobstore.write_progress(job_dir, stage, 0, 1, reason[:200], state="failed")
    jobstore.write_meta(job_dir, status="failed", stage=stage, error=reason,
                        fallback_reason=reason, finished_at=time.time())


def _run_fast(job_dir: Path, timeout: float) -> tuple[str, str | None]:
    """The build and the detector side by side. Returns (stage, why it failed or None)."""
    env = _env(job_dir) | config.FAST
    logs = {k: job_dir / "logs" / f"{k}.log" for k in ("fast", "detect")}
    cmds = {"fast": [config.RECON_PY, "-m", "recon3d.stage_fast", "--job", str(job_dir)],
            "detect": [sys.executable, "-m", "recon3d.stage_detect", "--job", str(job_dir), "--wait", "120"]}
    jobstore.write_progress(job_dir, "extract", 0, 1, "starting")
    procs, files = {}, []
    until = time.time() + timeout
    try:
        for k, cmd in cmds.items():
            files.append(open(logs[k], "wb"))
            try:
                procs[k] = subprocess.Popen(cmd, cwd=str(config.REPO), stdout=files[-1], stderr=subprocess.STDOUT,
                                            stdin=subprocess.DEVNULL, env=env)
            except OSError as e:
                return "extract", f"could not start {cmd[0]}: {e}"
        while any(p.poll() is None for p in procs.values()):
            broken = next((k for k, p in procs.items() if p.poll()), None)
            if broken or time.time() > until or jobstore.discarded(job_dir):
                break
            time.sleep(0.1)
        for k, p in procs.items():
            if p.poll():
                at = "detect" if k == "detect" else (jobstore.read_progress(job_dir) or {}).get("stage") or "surface"
                return at, _error(logs[k]) or f"{k} exited with code {p.returncode}"
        if any(p.poll() is None for p in procs.values()):
            return "surface", "timeout"
        return "lift", None
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.kill()
                p.wait()
        for f in files:
            f.close()


def _error(log: Path) -> str | None:
    for line in reversed(log.read_text(errors="replace").splitlines()):
        if line.startswith("ERROR:"):
            return line[6:].strip()
    return None


def _env(job_dir: Path | None) -> dict:
    env = dict(os.environ)
    config.CUDA_CACHE.mkdir(parents=True, exist_ok=True)
    env["CUDA_CACHE_PATH"] = str(config.CUDA_CACHE)
    env.setdefault("CUDA_CACHE_MAXSIZE", str(4 << 30))
    repo = str(config.REPO)
    env["PYTHONPATH"] = repo + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _run_stage(job_dir: Path, name: str, module: str, interp: str,
               timeout: float) -> tuple[int, str | None]:
    py = sys.executable if interp == "server" else config.RECON_PY
    log = job_dir / "logs" / f"{name}.log"
    env = _env(job_dir)
    meta = jobstore.read_meta(job_dir)
    if meta.get("mode") == "preview":
        env.update(RECON_MAX_VIEWS=str(min(36, config.MAX_VIEWS)),
                   RECON_FRAME_SIDE=str(min(768, config.FRAME_SIDE)),
                   RECON_INIT_POINTS=str(min(100_000, config.INIT_POINTS)))
    elif meta.get("fast"):
        env["RECON_ITERS"] = "15000"
    jobstore.write_progress(job_dir, name, 0, 1, "starting")
    with open(log, "wb") as lf:
        lf.write(f"=== recon3d stage {name} ({module}) interpreter={py} ===\n".encode())
        lf.flush()
        try:
            p = subprocess.run([py, "-m", module, "--job", str(job_dir)],
                               cwd=str(config.REPO), stdout=lf, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, env=env, timeout=timeout)
        except subprocess.TimeoutExpired:
            lf.write(b"ERROR: stage timeout\n")
            return 124, "timeout"
        except OSError as e:
            return 127, f"could not start {py}: {e}"
    return p.returncode, _error(log)
