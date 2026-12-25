"""SmileCheck SG backend: serves this prototype page on top of Daniel's models.

  1. mouth gate (mouth_gate.py)   - intraoral close-up / face photo cropped to the mouth / rejected
  2. YOLO detector (detector.py)  - boxes Calculus, Caries, Hypodontia, Mouth_Ulcer,
                                    Tooth_Discoloration

Both are imported from models/classifier/demo/Daniel/Codex rather than copied. The issue classifier
in that demo isn't loaded or used here: YOLO alone decides.

A photo is flagged when a box reaches the detector's weak cut (`weak_conf`, 0.15). A box at or above
its operating point (best.json `conf`) is "confident"; between the two it is shown as a possibility.
Each photo also carries YOLO's strongest score per condition, before any cut-off.

DEMO_MOUTH_GATE=0 turns the mouth gate off, and DEMO_DETECTOR can point at other YOLO weights.

The page sends any number of photos and videos. Every photo, and every frame of every video,
goes through the pipeline on its own; the results are then combined per source and across
sources (see _combine). Progress is streamed back as NDJSON so long videos show a counter.

Run from the repo root:  python prototype/Daniel/server.py   (or run.bat)
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEMO_DIR = REPO / "models" / "classifier" / "demo" / "Daniel" / "Codex"

sys.path.insert(0, str(DEMO_DIR))
from detector import ConditionDetector  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WORK_SIDE = 1280   # large enough that a mouth cropped out of a face photo still has detail

_weights = os.environ.get("DEMO_DETECTOR", "1")
DETECTOR = ConditionDetector(Path(_weights) if _weights not in {"", "0", "1"}
                             else REPO / "models" / "yolo_caries" / "weights" / "Daniel" / "best.pt", DEVICE)
FLAG_CONF = DETECTOR.weak_conf  # a photo with a box at/above this is flagged

# If the gate can't load (e.g. offline before CLIP is cached), whole photos are checked instead.
GATE = GATE_ERROR = None
if os.environ.get("DEMO_MOUTH_GATE", "1") != "0":
    try:
        from mouth_gate import MouthGate
        GATE = MouthGate(DEVICE, DEMO_DIR / "assets")
        GATE(Image.new("RGB", (320, 240), (128, 128, 128)))  # warm-up
    except Exception as gate_err:  # noqa: BLE001 - screening must still start
        GATE, GATE_ERROR = None, f"{type(gate_err).__name__}: {gate_err}"

MAX_UPLOAD_MB = 20                          # per photo
MAX_VIDEO_MB = int(os.environ.get("VIDEO_MAX_MB", "300"))
# Every frame is checked. Longer videos are sampled evenly down to this many frames.
VIDEO_MAX_FRAMES = int(os.environ.get("VIDEO_MAX_FRAMES", "1800"))
# A video is flagged when at least this share of its readable frames is flagged (and at
# least VIDEO_MIN_FLAGGED frames), so a single blurry frame can't flag a whole video.
VIDEO_FLAG_FRACTION = float(os.environ.get("VIDEO_FLAG_FRACTION", "0.1"))
VIDEO_MIN_FLAGGED = 2
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv", ".3gp"}

def _is_video(f: UploadFile) -> bool:
    return (f.content_type or "").startswith("video/") or Path(f.filename or "").suffix.lower() in VIDEO_EXT


def _decode(data: bytes) -> Image.Image:
    try:
        im = Image.open(io.BytesIO(data))
        if im.format == "JPEG":
            im.draft("RGB", (WORK_SIDE, WORK_SIDE))
        return ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        raise HTTPException(400, "Could not decode that file as an image.")


def _jpeg_data_url(im: Image.Image, side: int) -> str:
    im = im.copy()
    im.thumbnail((side, side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _check(im: Image.Image) -> dict:
    """Mouth gate -> YOLO. `p_issue` is the strongest score of any condition."""
    im.thumbnail((WORK_SIDE, WORK_SIDE), Image.LANCZOS)
    gate = None
    if GATE is not None:
        t0 = time.perf_counter()
        g = GATE(im)
        gate = g.as_dict() | {"gate_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
        if g.route == "rejected":
            return {"rejected": True, "gate": gate}
        im = g.image
    t0 = time.perf_counter()
    boxes, scores = DETECTOR.scan(im)
    det = {"boxes": boxes, "n_confident": sum(b["confident"] for b in boxes), "conf": DETECTOR.conf,
           "detector_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
    if boxes:  # only photos with something to draw carry an image (keeps long videos light)
        det["image"] = _jpeg_data_url(im, 720)
    p = max(scores.values())
    return {"rejected": False, "gate": gate, "p_issue": p, "flagged": p >= FLAG_CONF, "scores": scores, "detection": det}


def _run(src: bytes | Image.Image) -> dict:
    """One photo or frame through the pipeline; undecodable input counts as rejected."""
    try:
        return _check(_decode(src) if isinstance(src, bytes) else src)
    except HTTPException as e:
        return {"rejected": True, "gate": {"route": "rejected", "reason": "unreadable", "message": e.detail}}


def _frame_plan(path: str) -> tuple[int | None, set[int] | None]:
    """(frames we will check, frame indices to keep when sampling) for a video file."""
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return 0, None
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    if n <= 0:
        return None, None  # unknown length (some webm files): read until the end or the cap
    if n <= VIDEO_MAX_FRAMES:
        return n, None
    return VIDEO_MAX_FRAMES, set(np.linspace(0, n - 1, VIDEO_MAX_FRAMES).round().astype(int).tolist())


def _frames(path: str, keep: set[int] | None):
    """Yields (frame index, seconds, RGB PIL image). OpenCV applies the rotation metadata."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    i = yielded = 0
    try:
        while yielded < VIDEO_MAX_FRAMES:
            if keep is not None and i not in keep:
                if not cap.grab():
                    break
                i += 1
                continue
            ok, bgr = cap.read()
            if not ok:
                break
            # The decoder's own timestamp: phones record at a varying frame rate, so i / fps drifts.
            ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            t = ms / 1000 if ms > 0 or i == 0 else i / fps if fps else None
            yield i, (None if t is None else round(t, 3)), Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            i += 1
            yielded += 1
    finally:
        cap.release()


def _box_key(item: dict):
    """(confident, conf) of an item's strongest detector box, or None."""
    boxes = (item.get("detection") or {}).get("boxes") or []
    return max(((b["confident"], b["conf"]) for b in boxes), default=None)


def _combine(items: list[dict], sources: list[dict]) -> dict:
    ok = [p for p in items if not p["rejected"]]
    by_src: dict[int, list[dict]] = {}
    for p in ok:
        by_src.setdefault(p["source"], []).append(p)
    for s in sources:
        s["accepted"] = len(by_src.get(s["index"], []))
        s["reasons"] = dict(Counter((p.get("gate") or {}).get("reason") or "unreadable"
                                    for p in items if p["source"] == s["index"] and p["rejected"]))

    # `task` and `classifier` are for app builds older than this one, which still read them.
    out = {"task": "binary", "classifier": False, "threshold": FLAG_CONF, "photos": items,
           "sources": sources, "n_accepted": len(ok), "rejected": not ok}
    if not ok:
        return out

    # Per source: a photo's own score; for a video, the k-th highest frame score, so the video is
    # flagged exactly when at least k frames are. Any flagged source flags the screening (an issue
    # may only show from one angle).
    for s in sources:
        ps = sorted((p["p_issue"] for p in by_src.get(s["index"], [])), reverse=True)
        if not ps:
            s["flagged"] = False
            continue
        k = 1 if s["kind"] == "image" else min(len(ps), max(VIDEO_MIN_FLAGGED, math.ceil(VIDEO_FLAG_FRACTION * len(ps))))
        s["p_issue"] = ps[k - 1]
        s["flagged"] = s["p_issue"] >= FLAG_CONF
        s["flagged_frames"] = sum(p["flagged"] for p in by_src[s["index"]])
    scored = [s for s in sources if "p_issue" in s]
    out["p_issue"] = max(s["p_issue"] for s in scored)
    out["flagged"] = any(s["flagged"] for s in scored)
    pool = [p for p in ok if sources[p["source"]]["flagged"]] if out["flagged"] else ok

    # Strongest score per condition over the photos and frames that count, with no cut-off.
    out["scores"] = {c: max(p["scores"][c] for p in pool) for c in DETECTOR.classes}

    # Pool the detector's boxes per condition across the photos and frames that count.
    findings: dict[str, dict] = {}
    best = None  # (box key, item index) of the strongest box, to pick the photo to show
    for p in pool:
        for b in (p.get("detection") or {}).get("boxes") or []:
            f = findings.setdefault(b["class"], {"class": b["class"], "display_name": b["display_name"],
                                                 "conf": 0.0, "n": 0, "confident": False, "sources": []})
            f["conf"] = max(f["conf"], b["conf"])
            f["n"] += 1
            f["confident"] = f["confident"] or b["confident"]
            if p["source"] not in f["sources"]:
                f["sources"].append(p["source"])
        key = _box_key(p)
        if key is not None and (best is None or key > best[0]):
            best = (key, p["index"])
    out["findings"] = sorted(findings.values(), key=lambda f: (not f["confident"], -f["conf"]))
    out["detector_ran"] = True
    out["detector_conf"] = DETECTOR.conf
    out["show_photo"] = best[1] if best else pool[0]["index"]
    return out


def _line(obj: dict) -> bytes:
    return (json.dumps(obj) + "\n").encode()


def _stream(uploads: list[dict]):
    """Runs every photo and video frame, yielding NDJSON progress lines and then the result."""
    items: list[dict] = []
    sources: list[dict] = []
    try:
        for s, u in enumerate(uploads):
            src = {"index": s, "kind": u["kind"], "name": u["name"]}
            if u["kind"] == "video":
                src["planned"], u["keep"] = _frame_plan(u["path"])
            sources.append(src)
        planned = [1 if s["kind"] == "image" else s["planned"] for s in sources]
        total = None if None in planned else sum(planned)
        yield _line({"type": "start", "total": total})

        for s, u in zip(sources, uploads):
            if u["kind"] == "image":
                frames = [(None, None, u["data"])]
            else:
                frames = _frames(u["path"], u["keep"])
            first_ok = True
            # Only the frame with the best box keeps its detector image, so a long video doesn't send
            # hundreds of JPEGs. Every photo keeps its own, so the app can show them all.
            src_best = None
            n = 0
            for frame, t, payload in frames:
                item = {"index": len(items), "source": s["index"], "frame": frame, "t": t, **_run(payload)}
                n += 1
                if u["kind"] == "video" and not item["rejected"]:
                    s["width"], s["height"] = payload.size
                    if first_ok:  # a still of the video, shown when nothing is outlined
                        item["image"] = _jpeg_data_url(payload, 720)
                        first_ok = False
                    key = _box_key(item)
                    if key is not None:
                        if src_best is None or key > src_best[0]:
                            if src_best:
                                src_best[1]["detection"].pop("image", None)
                            src_best = (key, item)
                        else:
                            item["detection"].pop("image", None)
                items.append(item)
                yield _line({"type": "progress", "done": len(items), "total": total})
            s["frames"] = n
            if u["kind"] == "video" and n == 0:  # OpenCV couldn't open or decode it
                items.append({"index": len(items), "source": s["index"], "frame": None, "t": None, "rejected": True,
                              "gate": {"route": "rejected", "reason": "unreadable_video",
                                       "message": "Could not read that video."}})

        yield _line({"type": "result", **_combine(items, sources)})
    except Exception as e:  # report instead of cutting the stream off mid-way
        yield _line({"type": "error", "detail": f"{type(e).__name__}: {e}"})
    finally:
        for u in uploads:
            if u.get("path"):
                try:
                    os.unlink(u["path"])
                except OSError:
                    pass


def print_models() -> None:
    print(f"detector: {DETECTOR.run} on {DEVICE} | flags from {FLAG_CONF:.2f}, confident from {DETECTOR.conf:.2f}")
    print("mouth gate: " + ("on" if GATE else f"off ({GATE_ERROR or 'DEMO_MOUTH_GATE=0'})"))


app = FastAPI(title="SmileCheck SG", docs_url="/api/docs", openapi_url="/api/openapi.json")
# Lets the page also be opened from a separate local static server during development.
app.add_middleware(CORSMiddleware, allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
                   allow_methods=["GET", "POST"])


@app.middleware("http")
async def no_store(request, call_next):
    response = await call_next(request)
    if not request.url.path.startswith("/api"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/meta")
def meta():
    return {"task": "binary", "device": str(DEVICE), "flag_conf": FLAG_CONF, "detector": DETECTOR.info(),
            "mouth_gate": {"enabled": GATE is not None, "error": GATE_ERROR}, "recon": RECON_META or False}


@app.post("/api/predict")
async def predict(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(400, "Send at least one photo or video.")
    uploads = []
    try:
        for f in files:
            data = await f.read()
            name = f.filename or "upload"
            if not data:
                raise HTTPException(400, f"{name} is empty.")
            if _is_video(f):
                if len(data) > MAX_VIDEO_MB * 1024 * 1024:
                    raise HTTPException(413, f"{name} is larger than {MAX_VIDEO_MB} MB.")
                # OpenCV only decodes from a path: a temp file, deleted as soon as the request ends.
                fd, path = tempfile.mkstemp(suffix=Path(name).suffix.lower() or ".mp4", prefix="smilecheck-")
                with os.fdopen(fd, "wb") as out:
                    out.write(data)
                uploads.append({"kind": "video", "name": name, "path": path})
            else:
                if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(413, f"{name} is larger than {MAX_UPLOAD_MB} MB.")
                # Held in memory for this request only.
                uploads.append({"kind": "image", "name": name, "data": data})
    except HTTPException:
        for u in uploads:
            if u.get("path"):
                os.unlink(u["path"])
        raise
    return StreamingResponse(_stream(uploads), media_type="application/x-ndjson")


# ------------------------------------------------------------- 3D reconstruction (opt-in)
# recon3d turns a flagged video into a 3D gaussian splat of the mouth and lifts the 2D
# YOLO boxes into boxes inside that model. Purely additive: it needs RECON=1 in the
# environment, and nothing here may ever take the 2D screening above down with it.
RECON_META = None
try:
    sys.path.insert(0, str(HERE.parents[1]))  # repo root, for the recon3d package
    from recon3d import config as recon_config

    if recon_config.enabled():
        from recon3d import service as recon_service
        RECON_META = recon_service.attach(app)
except Exception as recon_err:  # noqa: BLE001 - missing venv/torch must not kill the server
    print(f"recon3d: unavailable ({type(recon_err).__name__}: {recon_err})")


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


app.mount("/css", StaticFiles(directory=HERE / "css"), name="css")
app.mount("/js", StaticFiles(directory=HERE / "js"), name="js")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PROTO_PORT", "8713"))
    print_models()
    print(f"videos: every frame, up to {VIDEO_MAX_FRAMES} per video")
    if RECON_META:
        print(f"recon3d: on ({RECON_META['trainer']} trainer, "
              f"{RECON_META['max_views']} views max, LiDAR zip accepted)")
    print(f"SmileCheck SG: http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
