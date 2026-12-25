"""HTTP surface: attach(app) wires /api/recon + /recon-assets into an existing FastAPI app.

Both servers call this when RECON=1 (see config.enabled). The worker thread starts on the
first request so import is side-effect-free.

  POST /api/recon                 multipart: files=<one video>, arkit=<zip, optional>
  POST /api/recon/{job_id}/retry  builds a failed job again from its own upload
  POST /api/recon/{job_id}/method {"method": "fast"|"detailed"}: shows that build, making it first if needed
  GET  /api/recon/{job_id}/status {"status": queued|running|done|failed, "stage", "progress",
                                   "result"?, "error"?, "elapsed_s"?}
  GET  /recon-assets/{job_id}/viewer       the 3D viewer page
  GET  /recon-assets/{job_id}/{model.ply|boxes.json|metrics.json|out/...}
  GET  /recon-static/...                   viewer's own js/css/vendor files
"""
from __future__ import annotations

import json
import re
import shutil
import threading
import zipfile
from pathlib import Path

from typing import Annotated, Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, jobstore, orchestrator

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv", ".3gp"}
_ASSET = re.compile(r"^(viewer|video\.mp4|out/[A-Za-z0-9_.\-/]+|[A-Za-z0-9_.\-]+\.(json|ply|npy|png))$")

_router = APIRouter()
_worker_started = False


def _ensure_worker() -> None:
    global _worker_started
    if not _worker_started:
        orchestrator.start_worker()
        _worker_started = True


@_router.post("/api/recon")
async def recon_start(files: list[UploadFile] = File(default=[]),
                      arkit: UploadFile | None = File(None),
                      mode: Annotated[str, Form()] = "") -> dict:
    mode = mode.strip().lower() or "preview"
    if mode not in ("preview", "detailed", "fast"):
        raise HTTPException(400, "Choose a preview, fast or detailed reconstruction.")
    _ensure_worker()
    videos = [f for f in (files or []) if f.filename]
    if len(videos) > 1:
        raise HTTPException(400, "Send one video at most.")
    if not videos and arkit is None:
        raise HTTPException(400, "Send a video, an ARKit recording, or both.")

    job = jobstore.new_job()

    has_arkit = False
    if arkit is not None and arkit.filename:
        zp = job / "arkit.zip"
        with open(zp, "wb") as out:
            while chunk := await arkit.read(1 << 20):
                out.write(chunk)
        try:
            _safe_extract(zp, job / "arkit")
            has_arkit = (job / "arkit" / "manifest.jsonl").exists()
            if not has_arkit:
                raise HTTPException(400, "arkit bundle has no manifest.jsonl.")
        except zipfile.BadZipFile:
            raise HTTPException(400, "arkit bundle is not a zip file.")
        finally:
            zp.unlink(missing_ok=True)

    written = 0
    if videos:
        video = videos[0]
        suffix = Path(video.filename or "").suffix.lower()
        ctype = video.content_type or ""
        if suffix not in VIDEO_EXT and not ctype.startswith("video/"):
            shutil.rmtree(job, ignore_errors=True)
            raise HTTPException(400, "That file is not a video we can decode.")
        dst = job / "video.mp4"
        limit = config.MAX_VIDEO_MB * 1024 * 1024
        with open(dst, "wb") as out:
            while chunk := await video.read(1 << 20):
                written += len(chunk)
                if written > limit:
                    out.close()
                    shutil.rmtree(job, ignore_errors=True)
                    raise HTTPException(413, f"Video larger than {config.MAX_VIDEO_MB} MB.")
                out.write(chunk)
        if written == 0:
            dst.unlink(missing_ok=True)   # empty video alongside an ARKit recording: ignore it
    if not has_arkit and written == 0:
        shutil.rmtree(job, ignore_errors=True)
        raise HTTPException(400, "Empty upload.")

    jobstore.write_meta(job, has_arkit=has_arkit, video_bytes=written,
                        mode="detailed" if mode == "fast" else mode, fast=mode == "fast",
                        client=str(arkit.filename) if has_arkit else None)
    orchestrator.enqueue(job)
    return {"job_id": job.name}


def start_from(video: Path, fast: bool = False) -> str:
    """A build of a video that is already on this server. Returns the job id."""
    _ensure_worker()
    job = jobstore.new_job()
    shutil.copyfile(video, job / "video.mp4")
    jobstore.write_meta(job, has_arkit=False, video_bytes=video.stat().st_size, mode="detailed", fast=fast, client=None)
    orchestrator.enqueue(job)
    return job.name


@_router.post("/api/recon/{job_id}/retry")
async def recon_retry(job_id: str) -> dict:
    job = jobstore.job_dir(job_id)
    if job is None or not ((job / "video.mp4").is_file() or (job / "arkit").is_dir()):
        raise HTTPException(404, "That video is no longer on the server.")
    if jobstore.read_meta(job).get("status") == "failed":  # otherwise it is already on its way, or done
        _ensure_worker()
        jobstore.reset(job)
        orchestrator.enqueue(job)
    return {"job_id": job.name}


class Method(BaseModel):
    method: Literal["fast", "detailed"]


_switching = threading.Lock()


@_router.post("/api/recon/{job_id}/method")
def recon_method(job_id: str, body: Method) -> dict:
    job = jobstore.job_dir(job_id)
    if job is None:
        raise HTTPException(404, "That 3D view is no longer on the server.")
    with _switching:
        meta = jobstore.read_meta(job)
        if meta.get("status") in ("queued", "running"):
            raise HTTPException(409, "This 3D view is still being built. Switch when it is done.")
        now = jobstore.methods(job, meta)
        if meta.get("status") == "done" and now["current"] == body.method:
            return {"job_id": job.name}
        if body.method not in now["ready"] and not now["can_build"]:
            raise HTTPException(404, "That video is no longer on the server, so it can't be built again.")
        try:
            jobstore.put_aside(job)
            if jobstore.bring_back(job, body.method):
                return {"job_id": job.name}
        except OSError:       # Windows: someone is downloading the model this moment
            raise HTTPException(409, "The 3D view is in use. Try again in a moment.")
        _ensure_worker()
        jobstore.reset(job)
        jobstore.write_meta(job, mode="detailed", fast=body.method == "fast")
        orchestrator.enqueue(job)
    return {"job_id": job.name}


def _safe_extract(zp: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp) as z:
        for info in z.infolist():
            name = info.filename.replace("\\", "/")
            if name.startswith("/") or ".." in Path(name).parts:
                continue
            target = dest / name
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out)


@_router.get("/api/recon/{job_id}/status")
async def recon_status(job_id: str) -> dict:
    job = jobstore.job_dir(job_id)
    if job is None:
        raise HTTPException(404, "No such job.")
    st = jobstore.status(job)
    stages, overall = orchestrator.stage_view(job)
    if st.get("status") == "done":
        overall = 100.0
    st["stages"] = stages
    st["overall"] = overall
    if st.get("status") == "done":
        res = st.get("result") or {}
        mode = st.get("mode", "detailed")
        ply = "points.ply" if mode == "preview" else (
            "mesh.ply" if (job / "out" / "mesh.ply").exists()
            and not (job / "out" / "model.ply").exists() else "model.ply")
        st["result"] = res | {
            "mode": mode,
            "viewer_url": f"/recon-assets/{job_id}/viewer",
            "ply_url": f"/recon-assets/{job_id}/out/{ply}",
            "boxes_url": f"/recon-assets/{job_id}/out/boxes.json",
            "metrics_url": f"/recon-assets/{job_id}/out/metrics.json",
        }
    return st


@_router.get("/recon-demo")
async def recon_demo():
    """The self-contained demo page: upload video -> watch every pipeline stage with
    progress bars -> view the full 3D model. Plain HTML/JS, served from the viewer dir."""
    page = config.VIEWER_DIR / "demo.html"
    if not page.exists():
        raise HTTPException(404, "demo.html not installed.")
    return Response(content=page.read_text(encoding="utf-8"), media_type="text/html")


@_router.get("/recon-demo/sample")
async def recon_demo_sample():
    """Redirect to the newest stored job's upload video so the demo works without a phone."""
    if config.JOBS_ROOT.is_dir():
        jobs = sorted((d for d in config.JOBS_ROOT.iterdir() if (d / "video.mp4").is_file()),
                      key=lambda d: d.stat().st_mtime, reverse=True)
        if jobs:
            return FileResponse(jobs[0] / "video.mp4", media_type="video/mp4",
                                filename="sample.mp4")
    raise HTTPException(404, "No sample video stored on this server yet.")


@_router.api_route("/recon-assets/{job_id}/{asset:path}", methods=["GET", "HEAD"])
async def recon_asset(job_id: str, asset: str):
    job = jobstore.job_dir(job_id)
    if job is None or not _ASSET.match(asset):
        raise HTTPException(404, "Not found.")
    if asset == "viewer":
        page = config.VIEWER_DIR / "index.html"
        if not page.exists():
            raise HTTPException(404, "Viewer assets not installed.")
        html = page.read_text(encoding="utf-8")
        boot = json.dumps({"base": f"/recon-assets/{job_id}/",
                           "static": "/recon-static/"})
        return Response(content=html.replace("/*BOOT_JSON*/null", boot),
                        media_type="text/html",
                        headers={"Cache-Control": "no-cache"})
    path = (job / asset).resolve()
    if not str(path).startswith(str(job.resolve())) or not path.is_file():
        raise HTTPException(404, "Not found.")
    media = {".ply": "application/octet-stream", ".json": "application/json",
             ".npy": "application/octet-stream", ".png": "image/png"}.get(path.suffix.lower(),
                                                                          "application/octet-stream")
    return FileResponse(path, media_type=media,
                        headers={"Cache-Control": "no-cache"})


class _NoCacheStatic(StaticFiles):
    """Revalidate on every load (cheap 304s) so viewer.js edits land immediately
    instead of hiding behind Chrome's heuristic cache freshness."""

    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers.setdefault("Cache-Control", "no-cache")
        return resp


def attach(app) -> dict:
    """Mount the recon routes; returns meta additions for the server's /api/meta."""
    app.include_router(_router)
    if config.VIEWER_DIR.is_dir():
        app.mount("/recon-static", _NoCacheStatic(directory=config.VIEWER_DIR), name="recon-static")
    config.JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    orchestrator.fail_interrupted()
    if config.WARM_UP and config.surface_ready():
        _ensure_worker()      # it prepares the graphics card while there is nothing to build
    return {"recon": True, "trainer": config.TRAINER, "max_views": config.MAX_VIEWS,
            "fast": config.surface_ready()}
