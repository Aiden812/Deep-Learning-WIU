"""Saved screenings: a record, the photo its result shows, and everything that was added, visible only to the person who made them.

The app saves a screening right after /api/predict answers. The photo is re-encoded here, which
shrinks it and drops its metadata (including GPS position). Records are in accounts.py's database;
photos are in userdata/photos/<user id>/<screening id>.jpg.

When there was a video or more than one photo, each of them is sent after the screening is saved, with
its "track": its own finding and the outlines the result page draws on it. They are in
userdata/media/<user id>/<screening id>/ as <n>.<ext> and <n>.json. The track is written last, so a
file without one is an upload that never finished.

3D views stay where recon3d built them. The `models` table says which screening each belongs to, and a
marker in the build's folder keeps it out of recon3d's own clean-up until the screening is deleted.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import secrets
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

import accounts
from accounts import Confirm, current_user, db

CONDITIONS = {"calculus", "caries", "discolouration", "ulcer", "hypodontia", "normal", "check"}
MAX_RECORD = 64 * 1024
MAX_PHOTO = 25 * 1024 * 1024
PHOTO_SIDE = 1280
THUMB_SIDE = 320
MAX_VIDEO = int(os.environ.get("VIDEO_MAX_MB", "300")) * 1024 * 1024  # the same limit as /api/predict
MAX_MEDIA = 100                # photos and videos per screening
MAX_TRACK = 8 * 1024 * 1024    # outlines for every frame of a long video
VIDEO_TYPES = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm",
               ".avi": "video/x-msvideo", ".mkv": "video/x-matroska", ".3gp": "video/3gpp"}
MEDIA_TYPES = VIDEO_TYPES | {".jpg": "image/jpeg"}
_CLIENT_ID = re.compile(r"^[A-Za-z0-9-]{8,64}$")

router = APIRouter(prefix="/api")

# Set by server.py: recon3d's job store when it is installed, and its service while 3D views are on.
jobs = None
recon = None


def _photo_path(user_id: int, sid: str) -> Path:
    return accounts.USERDATA / "photos" / str(user_id) / f"{sid}.jpg"


def _media_dir(user_id: int, sid: str) -> Path:
    return accounts.USERDATA / "media" / str(user_id) / sid


def _media_path(folder: Path, n: int) -> Path | None:
    return next((p for p in folder.glob(f"{n}.*") if p.suffix in MEDIA_TYPES), None)


def _media(row) -> list[int]:
    """The numbers of the photos and videos kept with a screening, in the order they were added."""
    return sorted(int(p.stem) for p in _media_dir(row["user_id"], row["id"]).glob("*.json"))


def _job_ids(con, where: str, value) -> list[str]:
    return [r["job_id"] for r in con.execute(
        f"SELECT job_id FROM models WHERE screening_id IN (SELECT id FROM screenings WHERE {where} = ?)", (value,))]


def _discard(job_ids: list[str]) -> None:
    for job in job_ids if jobs else []:
        jobs.discard(job)


def _models(row) -> list[dict]:
    """The 3D views of a screening that are still there. None while 3D views are off: they can't be shown."""
    if not recon:
        return []
    with db() as con:
        rows = con.execute("SELECT job_id, name FROM models WHERE screening_id = ? ORDER BY created_at, rowid", (row["id"],)).fetchall()
    return [{"job": r["job_id"], "name": r["name"]} for r in rows if jobs.job_dir(r["job_id"])]


def _view(row) -> dict:
    return {"id": row["id"], "created_at": row["created_at"], "condition": row["condition"],
            "has_photo": bool(row["has_photo"]), "media": _media(row), "models": _models(row), "record": json.loads(row["record"])}


def _own(request: Request, sid: str):
    """The screening, only if it belongs to the caller. Someone else's looks like it doesn't exist."""
    user = current_user(request)
    with db() as con:
        row = con.execute("SELECT * FROM screenings WHERE id = ? AND user_id = ?", (sid, user["id"])).fetchone()
    if not row:
        raise HTTPException(404, "That screening isn't in your history.")
    return row


def _clean_photo(data: bytes) -> bytes:
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise HTTPException(400, "That photo couldn't be read.")
    im.thumbnail((PHOTO_SIDE, PHOTO_SIDE), Image.LANCZOS)
    out = io.BytesIO()
    im.save(out, "JPEG", quality=85)  # a fresh file: no EXIF is carried over
    return out.getvalue()


def _remove_files(user_id: int) -> None:
    for folder in (_photo_path(user_id, "x").parent, _media_dir(user_id, "x").parent):
        shutil.rmtree(folder, ignore_errors=True)


def _drop_metadata(path: Path) -> None:
    """Blanks the tags of an MP4 or MOV in place: where it was filmed, the phone's model and so on.
    They sit in `udta` and `meta` boxes. Turning those into empty `free` boxes keeps every offset."""
    with open(path, "r+b") as f:
        def walk(at: int, end: int, inside: bool) -> None:
            while at + 8 <= end:
                f.seek(at)
                head = f.read(16)
                size, kind, start = int.from_bytes(head[:4], "big"), head[4:8], at + 8
                if size == 1:
                    size, start = int.from_bytes(head[8:16], "big"), at + 16
                elif size == 0:
                    size = end - at
                if size < start - at or at + size > end:
                    return  # not a box: leave the rest alone
                if inside and kind in (b"udta", b"meta"):
                    f.seek(at + 4)
                    f.write(b"free")
                    f.seek(start)
                    f.write(bytes(at + size - start))
                elif kind in (b"moov", b"trak"):
                    walk(start, at + size, True)
                at += size
        walk(0, path.stat().st_size, False)


@router.post("/history")
def save(request: Request, record: str = Form(...), client_id: str = Form(...), save_once: str = Form(""),
         photo: UploadFile | None = File(None), photo_data: str = Form("")):
    """The photo comes as a file (photo) or, when the app only has the server's own preview of it,
    as a data: URL (photo_data). save_once is sent when someone taps Save on one result, which is
    enough for that result even if they don't save every result."""
    user = current_user(request)
    if save_once != "yes" and not accounts.consent_of(user["id"])["history"]:
        raise HTTPException(403, "Saving to history is turned off.")
    if not _CLIENT_ID.match(client_id):
        raise HTTPException(400, "Bad client_id.")
    if len(record) > MAX_RECORD:
        raise HTTPException(413, "That result is too large to save.")
    try:
        rec = json.loads(record)
    except (ValueError, RecursionError):
        raise HTTPException(400, "That result couldn't be read.")
    if not isinstance(rec, dict) or rec.get("key") not in CONDITIONS or rec.get("demo"):
        raise HTTPException(400, "Only real screening results can be saved.")

    # A retry after a lost reply returns the first copy instead of saving a second.
    with db() as con:
        row = con.execute("SELECT * FROM screenings WHERE user_id = ? AND client_id = ?", (user["id"], client_id)).fetchone()
    if row:
        return _view(row)

    jpeg = None
    if photo is not None or photo_data:
        try:
            data = photo.file.read(MAX_PHOTO + 1) if photo is not None else base64.b64decode(photo_data.partition(",")[2])
        except ValueError:
            raise HTTPException(400, "That photo couldn't be read.")
        if len(data) > MAX_PHOTO:
            raise HTTPException(413, "That photo is too large to save.")
        jpeg = _clean_photo(data)

    sid = uuid.uuid4().hex
    path = _photo_path(user["id"], sid)
    try:
        if jpeg:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(jpeg)
        with db() as con:
            con.execute("INSERT INTO screenings (id, user_id, client_id, created_at, condition, record, has_photo) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (sid, user["id"], client_id, time.time(), rec["key"], json.dumps(rec), int(bool(jpeg))))
            row = con.execute("SELECT * FROM screenings WHERE id = ?", (sid,)).fetchone()
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return _view(row)


@router.get("/history")
def list_all(request: Request):
    user = current_user(request)
    with db() as con:
        rows = con.execute("SELECT * FROM screenings WHERE user_id = ? ORDER BY created_at DESC", (user["id"],)).fetchall()
    return {"screenings": [_view(r) for r in rows]}


@router.delete("/history")
def delete_all(request: Request):
    user = current_user(request)
    with db() as con:
        built = _job_ids(con, "user_id", user["id"])
        n = con.execute("DELETE FROM screenings WHERE user_id = ?", (user["id"],)).rowcount
    _remove_files(user["id"])
    _discard(built)
    return {"deleted": n}


@router.get("/history/{sid}")
def get_one(sid: str, request: Request):
    return _view(_own(request, sid))


@router.get("/history/{sid}/photo")
def get_photo(sid: str, request: Request, thumb: bool = False):
    row = _own(request, sid)
    path = _photo_path(row["user_id"], row["id"])
    if not row["has_photo"] or not path.is_file():
        raise HTTPException(404, "No photo was saved for this screening.")
    headers = {"Cache-Control": "private, no-store"}
    if thumb:  # small copy for lists
        im, out = Image.open(path), io.BytesIO()
        im.thumbnail((THUMB_SIDE, THUMB_SIDE))
        im.save(out, "JPEG", quality=80)
        return Response(out.getvalue(), media_type="image/jpeg", headers=headers)
    return FileResponse(path, media_type="image/jpeg", headers=headers)


def _keep_media(row, n: int, name: str, src, track: dict) -> dict:
    suffix = Path(name).suffix.lower() if track.get("kind") == "video" else ".jpg"
    if suffix not in MEDIA_TYPES:
        raise HTTPException(400, "That file isn't a video we can keep.")
    folder = _media_dir(row["user_id"], row["id"])
    folder.mkdir(parents=True, exist_ok=True)
    part, size = folder / f"{n}-{uuid.uuid4().hex}.part", 0
    try:
        if suffix == ".jpg":
            data = src.read(MAX_PHOTO + 1)
            if len(data) > MAX_PHOTO:
                raise HTTPException(413, "That photo is too large to save.")
            part.write_bytes(_clean_photo(data))
        else:
            with open(part, "wb") as out:
                while chunk := src.read(1 << 20):
                    size += len(chunk)
                    if size > MAX_VIDEO:
                        raise HTTPException(413, "That video is too large to save.")
                    out.write(chunk)
            if not size:
                raise HTTPException(400, "That video is empty.")
            if suffix in {".mp4", ".m4v", ".mov", ".3gp"}:
                _drop_metadata(part)
        for old in folder.glob(f"{n}.*"):  # a retry replaces the first try
            old.unlink()
        part.replace(folder / f"{n}{suffix}")
        (folder / f"{n}.json").write_text(json.dumps(track), encoding="utf-8")
    finally:
        part.unlink(missing_ok=True)
    with db() as con:
        still = con.execute("SELECT 1 FROM screenings WHERE id = ?", (row["id"],)).fetchone()
    if not still:  # deleted while this was being sent
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(404, "That screening isn't in your history.")
    return _view(row)


@router.post("/history/{sid}/media/{n}")
async def add_media(sid: str, n: int, request: Request):
    """Form fields: track (JSON), and the photo or video as a file (file) or a data: URL (data). Read by
    hand, because a long video's track is larger than the 1 MB that a text field is normally allowed.
    `kind` in the track says what the file is: "video", or anything else for a picture."""
    row = await run_in_threadpool(_own, request, sid)
    if not 0 <= n < MAX_MEDIA:
        raise HTTPException(400, "That is too many photos and videos for one screening.")
    async with request.form(max_files=1, max_fields=2, max_part_size=MAX_TRACK) as form:
        file, data, track = form.get("file"), form.get("data"), form.get("track")
        try:
            track = json.loads(track) if isinstance(track, str) else None
            src = file.file if hasattr(file, "file") else io.BytesIO(base64.b64decode(data.partition(",")[2])) if isinstance(data, str) else None
        except (ValueError, RecursionError):
            track = src = None
        if not isinstance(track, dict) or src is None:
            raise HTTPException(400, "That photo or video couldn't be read.")
        return await run_in_threadpool(_keep_media, row, n, getattr(file, "filename", None) or "", src, track)


def _own_media(request: Request, sid: str, n: int) -> tuple[Path, Path]:
    row = _own(request, sid)
    folder = _media_dir(row["user_id"], row["id"])
    path, track = _media_path(folder, n), folder / f"{n}.json"
    if path is None or not track.is_file():
        raise HTTPException(404, "That photo or video wasn't saved.")
    return path, track


@router.get("/history/{sid}/media/{n}")
def get_media(sid: str, n: int, request: Request):
    path, _ = _own_media(request, sid, n)
    return FileResponse(path, media_type=MEDIA_TYPES[path.suffix], headers={"Cache-Control": "private, no-store"})


@router.get("/history/{sid}/media/{n}/track")
def get_track(sid: str, n: int, request: Request):
    _, track = _own_media(request, sid, n)
    return FileResponse(track, media_type="application/json", headers={"Cache-Control": "private, no-store"})


class Model(BaseModel):
    job_id: str = Field(pattern=r"^[0-9a-f]{12}$")
    name: str = Field("", max_length=300)


def _need_recon() -> None:
    if not recon:
        raise HTTPException(503, "3D views are off on this server.")


def _link(row, job_id: str, name: str) -> None:
    try:
        with db() as con:
            con.execute("INSERT OR IGNORE INTO models (job_id, screening_id, name, created_at) VALUES (?, ?, ?, ?)",
                        (job_id, row["id"], name[:80], time.time()))
            owner = con.execute("SELECT screening_id FROM models WHERE job_id = ?", (job_id,)).fetchone()
    except sqlite3.IntegrityError:  # deleted a moment ago
        jobs.discard(job_id)
        raise HTTPException(404, "That screening isn't in your history.")
    if owner["screening_id"] != row["id"]:
        raise HTTPException(409, "That 3D view belongs to another result.")
    jobs.pin(job_id)


@router.post("/history/{sid}/models")
def add_model(sid: str, body: Model, request: Request):
    """Keeps a 3D view that was started from this screening's video."""
    row = _own(request, sid)
    _need_recon()
    if not jobs.job_dir(body.job_id):
        raise HTTPException(404, "That 3D view is no longer on the server.")
    _link(row, body.job_id, body.name)
    return _view(row)


@router.post("/history/{sid}/models/build")
def build_models(sid: str, request: Request, method: Literal["fast", "detailed"] = "detailed"):
    """Builds the 3D views of a saved screening that has none, from its saved videos."""
    row = _own(request, sid)
    _need_recon()
    folder = _media_dir(row["user_id"], row["id"])
    with _build_lock:  # a double tap starts one build
        if not _models(row):
            for n in _media(row):
                path = _media_path(folder, n)
                if path and path.suffix in VIDEO_TYPES:
                    label = json.loads((folder / f"{n}.json").read_text(encoding="utf-8")).get("label")
                    _link(row, recon.start_from(path, fast=method == "fast"), str(label or "Video"))
    return _view(row)


@router.delete("/history/{sid}")
def delete_one(sid: str, request: Request):
    row = _own(request, sid)
    with db() as con:
        built = _job_ids(con, "id", row["id"])
        con.execute("DELETE FROM screenings WHERE id = ?", (row["id"],))
    _discard(built)
    _photo_path(row["user_id"], row["id"]).unlink(missing_ok=True)
    shutil.rmtree(_media_dir(row["user_id"], row["id"]), ignore_errors=True)
    return {"ok": True}


@router.post("/me/delete")
def delete_account(body: Confirm, request: Request):
    user = accounts.confirm_password(request, body.password)
    with db() as con:
        built = _job_ids(con, "user_id", user["id"])
        con.execute("DELETE FROM users WHERE id = ?", (user["id"],))  # sessions, screenings and models cascade
    _remove_files(user["id"])
    _discard(built)
    return {"ok": True}


# ------------------------------------------------------------------ data download
# A browser or phone opens the download as a plain link, which can't carry the sign-in token. So the
# app asks for a link that works once and only for a few minutes.
TICKET_S = 300
_build_lock = threading.Lock()
_tickets: dict[str, tuple[int, float]] = {}
_lock = threading.Lock()


@router.post("/me/export")
def make_export(request: Request):
    user = current_user(request)
    ticket, now = secrets.token_urlsafe(32), time.time()
    with _lock:
        for k in [k for k, (_, t) in _tickets.items() if t < now]:
            del _tickets[k]
        _tickets[ticket] = (user["id"], now + TICKET_S)
    return {"url": f"/api/export/{ticket}"}


@router.get("/export/{ticket}")
def download_export(ticket: str):
    with _lock:
        user_id, expires = _tickets.pop(ticket, (None, 0.0))
    if user_id is None or expires < time.time():
        raise HTTPException(404, "This download link has expired. Make a new one in Account.")
    with db() as con:
        user = con.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        rows = con.execute("SELECT * FROM screenings WHERE user_id = ? ORDER BY created_at", (user_id,)).fetchall()
    if not user:
        raise HTTPException(404, "That account no longer exists.")
    iso = lambda t: datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds")  # noqa: E731
    # On disk, not in memory: saved videos can add up to gigabytes.
    fd, name = tempfile.mkstemp(prefix="smilecheck-export-", suffix=".zip")
    os.close(fd)
    with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
        screenings = []
        for r in rows:
            item, path = _view(r), _photo_path(user_id, r["id"])
            item["created_at"] = iso(r["created_at"])
            if r["has_photo"] and path.is_file():
                item["photo"] = f"photos/{r['id']}.jpg"
                z.write(path, item["photo"])
            item["media"] = []
            for n in _media(r):
                path = _media_path(_media_dir(user_id, r["id"]), n)
                if path:
                    item["media"].append(f"media/{r['id']}-{n}{path.suffix}")
                    z.write(path, item["media"][-1], zipfile.ZIP_STORED)
            item["models"] = []
            for m in _models(r):
                folder = jobs.job_dir(m["job"]) / "out"
                path = next((p for p in (folder / "mesh.glb", folder / "model.ply", folder / "points.ply") if p.is_file()), None)
                if path and jobs.read_meta(folder.parent).get("status") == "done":
                    item["models"].append(f"models/{r['id']}-{m['job']}{path.suffix}")
                    z.write(path, item["models"][-1])
            screenings.append(item)
        profile = accounts.public(user) | {"created_at": iso(user["created_at"])}
        choices = [{"kind": c["kind"], "agreed": bool(c["granted"]), "wording": c["version"], "at": iso(c["created_at"])}
                   for c in accounts.consent_log(user_id)]
        z.writestr("smilecheck.json", json.dumps({"account": profile, "consents": choices, "screenings": screenings}, indent=2, ensure_ascii=False))
    return FileResponse(name, media_type="application/zip", filename="smilecheck-data.zip", headers={"Cache-Control": "no-store"},
                        background=BackgroundTask(os.unlink, name))
