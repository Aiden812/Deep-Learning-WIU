"""Saved screenings: one record and one result photo each, visible only to the person who made them.

The app saves a screening right after /api/predict answers. The photo is re-encoded here, which
shrinks it and drops its metadata (including GPS position). Records are in accounts.py's database;
photos are in userdata/photos/<user id>/<screening id>.jpg.
"""

from __future__ import annotations

import base64
import io
import json
import re
import secrets
import shutil
import threading
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps

import accounts
from accounts import Confirm, current_user, db

CONDITIONS = {"calculus", "caries", "discolouration", "ulcer", "hypodontia", "normal", "check"}
MAX_RECORD = 64 * 1024
MAX_PHOTO = 25 * 1024 * 1024
PHOTO_SIDE = 1280
THUMB_SIDE = 320
_CLIENT_ID = re.compile(r"^[A-Za-z0-9-]{8,64}$")

router = APIRouter(prefix="/api")


def _photo_path(user_id: int, sid: str) -> Path:
    return accounts.USERDATA / "photos" / str(user_id) / f"{sid}.jpg"


def _view(row) -> dict:
    return {"id": row["id"], "created_at": row["created_at"], "condition": row["condition"],
            "has_photo": bool(row["has_photo"]), "record": json.loads(row["record"])}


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
        n = con.execute("DELETE FROM screenings WHERE user_id = ?", (user["id"],)).rowcount
    shutil.rmtree(_photo_path(user["id"], "x").parent, ignore_errors=True)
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


@router.delete("/history/{sid}")
def delete_one(sid: str, request: Request):
    row = _own(request, sid)
    with db() as con:
        con.execute("DELETE FROM screenings WHERE id = ?", (row["id"],))
    _photo_path(row["user_id"], row["id"]).unlink(missing_ok=True)
    return {"ok": True}


@router.post("/me/delete")
def delete_account(body: Confirm, request: Request):
    user = accounts.confirm_password(request, body.password)
    with db() as con:
        con.execute("DELETE FROM users WHERE id = ?", (user["id"],))  # sessions and screenings cascade
    shutil.rmtree(_photo_path(user["id"], "x").parent, ignore_errors=True)
    return {"ok": True}


# ------------------------------------------------------------------ data download
# A browser or phone opens the download as a plain link, which can't carry the sign-in token. So the
# app asks for a link that works once and only for a few minutes.
TICKET_S = 300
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
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        screenings = []
        for r in rows:
            item, path = _view(r), _photo_path(user_id, r["id"])
            item["created_at"] = iso(r["created_at"])
            if r["has_photo"] and path.is_file():
                item["photo"] = f"photos/{r['id']}.jpg"
                z.write(path, item["photo"])
            screenings.append(item)
        profile = accounts.public(user) | {"created_at": iso(user["created_at"])}
        choices = [{"kind": c["kind"], "agreed": bool(c["granted"]), "wording": c["version"], "at": iso(c["created_at"])}
                   for c in accounts.consent_log(user_id)]
        z.writestr("smilecheck.json", json.dumps({"account": profile, "consents": choices, "screenings": screenings}, indent=2, ensure_ascii=False))
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="smilecheck-data.zip"', "Cache-Control": "no-store"})
