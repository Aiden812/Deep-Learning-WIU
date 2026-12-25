"""Accounts for the SmileCheck SG app: sign-up, sign-in, sessions, recovery and the profile.

Everything lives in one SQLite file, userdata/smilecheck.db (git-ignored; PROTO_USERDATA moves it).

  * Passwords are hashed with scrypt and a random salt per user.
  * A session is a random token. The app keeps the token; the database only keeps its SHA-256,
    so a copied database can't be used to sign in. Sessions expire after SESSION_DAYS.
  * There is no email service, so a forgotten password is reset with a recovery code shown once
    at sign-up (and again whenever a new one is made).
  * Repeated failed sign-ins are refused for a while, per email + address and per address.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

USERDATA = Path(os.environ.get("PROTO_USERDATA") or Path(__file__).resolve().parent / "userdata")
SESSION_DAYS = int(os.environ.get("PROTO_SESSION_DAYS", "30"))
MIN_PASSWORD = 8

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
# What the cost page may remember, and the values costs.py accepts.
PREFS = {
    "residency": {"citizen", "pr", "foreigner"},
    "tier": {"pioneer", "merdeka", "blue", "orange", "green", "none", "unknown"},
    "age": {"under60", "60plus"},
}

# Which terms people accepted. Change it here and in src/components/Consent.tsx whenever
# src/app/terms.tsx changes what is collected or why: everyone is asked again before their next check.
CONSENT_VERSION = "2026-12-25.4"

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  email TEXT NOT NULL UNIQUE,
  name TEXT NOT NULL,
  password TEXT NOT NULL,
  recovery TEXT NOT NULL,
  prefs TEXT NOT NULL DEFAULT '{}',
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
  token_hash TEXT PRIMARY KEY,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  created_at REAL NOT NULL,
  expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS screenings (
  id TEXT PRIMARY KEY,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  client_id TEXT NOT NULL,
  created_at REAL NOT NULL,
  condition TEXT NOT NULL,
  record TEXT NOT NULL,
  has_photo INTEGER NOT NULL DEFAULT 0,
  UNIQUE (user_id, client_id)
);
CREATE TABLE IF NOT EXISTS models (
  job_id TEXT PRIMARY KEY,
  screening_id TEXT NOT NULL REFERENCES screenings(id) ON DELETE CASCADE,
  name TEXT NOT NULL,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS consents (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  kind TEXT NOT NULL,
  granted INTEGER NOT NULL,
  version TEXT NOT NULL,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS consents_by_user ON consents (user_id, id);
CREATE INDEX IF NOT EXISTS models_by_screening ON models (screening_id);
CREATE INDEX IF NOT EXISTS screenings_by_user ON screenings (user_id, created_at DESC);
"""


@contextmanager
def db():
    """One short transaction: commits on success, rolls back on an error, always closes."""
    con = sqlite3.connect(USERDATA / "smilecheck.db", timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        with con:
            yield con
    finally:
        con.close()


def init() -> None:
    USERDATA.mkdir(parents=True, exist_ok=True)
    with db() as con:
        con.executescript(SCHEMA)
        con.execute("DELETE FROM sessions WHERE expires_at < ?", (time.time(),))


# ------------------------------------------------------------------ secrets
def _scrypt(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"{salt.hex()}${_scrypt(password, salt).hex()}"


def check_password(password: str, stored: str) -> bool:
    salt, digest = stored.split("$")
    return hmac.compare_digest(_scrypt(password, bytes.fromhex(salt)), bytes.fromhex(digest))


# Checked when the email is unknown, so both cases take the same time.
_DUMMY = hash_password(secrets.token_hex(8))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def new_recovery_code() -> str:
    raw = base64.b32encode(secrets.token_bytes(13)).decode()[:20]  # 100 random bits
    return "-".join(raw[i:i + 5] for i in range(0, 20, 5))


def _recovery_hash(code: str) -> str:
    return _sha(re.sub(r"[^A-Z2-7]", "", code.upper()))


# ------------------------------------------------------------------ throttling
WINDOW_S = 15 * 60
MAX_PER_EMAIL, MAX_PER_ADDRESS = 5, 30
_failures: dict[str, list[float]] = {}
_lock = threading.Lock()


def _keys(request: Request, email: str) -> list[tuple[str, int]]:
    ip = request.client.host if request.client else "?"
    return [(f"{ip}|{email}", MAX_PER_EMAIL), (ip, MAX_PER_ADDRESS)]


def _throttle(request: Request, email: str) -> None:
    now = time.time()
    with _lock:
        for key, limit in _keys(request, email):
            recent = [t for t in _failures.get(key, []) if now - t < WINDOW_S]
            if recent:
                _failures[key] = recent
            else:
                _failures.pop(key, None)
            if len(recent) >= limit:
                wait = int(WINDOW_S - (now - recent[-limit])) + 1
                raise HTTPException(429, f"Too many attempts. Try again in {max(1, round(wait / 60))} min.",
                                    headers={"Retry-After": str(wait)})


def _failed(request: Request, email: str) -> None:
    with _lock:
        for key, _ in _keys(request, email):
            _failures.setdefault(key, []).append(time.time())


def _succeeded(request: Request, email: str) -> None:
    with _lock:
        _failures.pop(_keys(request, email)[0][0], None)


# ------------------------------------------------------------------ sessions
def _start_session(con: sqlite3.Connection, user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    now = time.time()
    con.execute("INSERT INTO sessions VALUES (?, ?, ?, ?)", (_sha(token), user_id, now, now + SESSION_DAYS * 86400))
    return token


def bearer(request: Request) -> str:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


def user_for(token: str) -> dict | None:
    if not token:
        return None
    with db() as con:
        row = con.execute("SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id "
                          "WHERE s.token_hash = ? AND s.expires_at > ?", (_sha(token), time.time())).fetchone()
    return dict(row) if row else None


def current_user(request: Request) -> dict:
    """The signed-in user; server.py's middleware has already refused requests without one."""
    user = getattr(request.state, "user", None) or user_for(bearer(request))
    if not user:
        raise HTTPException(401, "Please sign in again.")
    return user


def public(user) -> dict:
    return {"email": user["email"], "name": user["name"], "prefs": json.loads(user["prefs"]),
            "created_at": user["created_at"], "consent": consent_of(user["id"])}


# ------------------------------------------------------------------ consent
# Two separate choices: having photos checked ("check", part of the terms accepted at sign-up), and
# keeping results and one photo each ("history", optional). Every change is a new row, so there is a dated record of what was agreed and when.
def consent_of(user_id: int) -> dict:
    """What the user currently agrees to. Agreement to an older wording doesn't count."""
    with db() as con:
        rows = con.execute("SELECT * FROM consents WHERE id IN (SELECT MAX(id) FROM consents WHERE user_id = ? GROUP BY kind)",
                           (user_id,)).fetchall()
    current = {r["kind"]: r for r in rows if r["version"] == CONSENT_VERSION}
    on = {k: r["created_at"] for k, r in current.items() if r["granted"]}
    return {"check": "check" in on, "check_at": on.get("check"), "history": "check" in on and "history" in on,
            "history_asked": "history" in current}  # False until they answer, so the app knows to ask


def _record_consent(con: sqlite3.Connection, user_id: int, changes: list[tuple[str, bool]]) -> None:
    con.executemany("INSERT INTO consents (user_id, kind, granted, version, created_at) VALUES (?, ?, ?, ?, ?)",
                    [(user_id, k, int(v), CONSENT_VERSION, time.time()) for k, v in changes])


def consent_log(user_id: int) -> list:
    with db() as con:
        return con.execute("SELECT * FROM consents WHERE user_id = ? ORDER BY id", (user_id,)).fetchall()


# ------------------------------------------------------------------ validation
def _email(raw: str) -> str:
    email = raw.strip().lower()
    if len(email) > 254 or not _EMAIL.match(email):
        raise HTTPException(400, "Enter a valid email address.")
    return email


def _name(raw: str) -> str:
    name = " ".join(raw.split())
    if not 1 <= len(name) <= 60:
        raise HTTPException(400, "Enter a name of up to 60 characters.")
    return name


def _new_password(raw: str) -> str:
    if len(raw) < MIN_PASSWORD:
        raise HTTPException(400, f"Use a password of at least {MIN_PASSWORD} characters.")
    if len(raw) > 200:
        raise HTTPException(400, "That password is too long.")
    return raw


# ------------------------------------------------------------------ routes
router = APIRouter(prefix="/api")


class SignUp(BaseModel):
    name: str
    email: str
    password: str
    terms: str = ""  # the version of the terms that was accepted


class SignIn(BaseModel):
    email: str
    password: str


class Recover(BaseModel):
    email: str
    code: str
    password: str


class Profile(BaseModel):
    name: str | None = None
    prefs: dict[str, str] | None = None


class Consent(BaseModel):
    version: str
    check: bool | None = None
    history: bool | None = None


class ChangePassword(BaseModel):
    current: str
    password: str


class Confirm(BaseModel):
    password: str


@router.post("/auth/sign-up")
def sign_up(body: SignUp):
    name, email, password = _name(body.name), _email(body.email), _new_password(body.password)
    if not body.terms:
        raise HTTPException(400, "Accept the Terms of Service to create an account.")
    if body.terms != CONSENT_VERSION:
        raise HTTPException(409, "The terms have changed. Reload the app, then read them again.")
    code = new_recovery_code()
    with db() as con:
        try:
            uid = con.execute("INSERT INTO users (email, name, password, recovery, created_at) VALUES (?, ?, ?, ?, ?)",
                              (email, name, hash_password(password), _recovery_hash(code), time.time())).lastrowid
        except sqlite3.IntegrityError:
            raise HTTPException(409, "There is already an account with that email. Sign in instead.")
        _record_consent(con, uid, [("check", True)])
        token = _start_session(con, uid)
        user = con.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
    return {"token": token, "user": public(user), "recovery_code": code}


@router.post("/auth/sign-in")
def sign_in(body: SignIn, request: Request):
    email = _email(body.email)
    _throttle(request, email)
    with db() as con:
        user = con.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    if not check_password(body.password[:200], user["password"] if user else _DUMMY) or not user:
        _failed(request, email)
        raise HTTPException(401, "That email and password don't match.")
    _succeeded(request, email)
    with db() as con:
        token = _start_session(con, user["id"])
    return {"token": token, "user": public(user)}


@router.post("/auth/recover")
def recover(body: Recover, request: Request):
    """Sets a new password with the recovery code, signs out everywhere, and issues a new code."""
    email, password = _email(body.email), _new_password(body.password)
    _throttle(request, email)
    with db() as con:
        user = con.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    if not user or not hmac.compare_digest(user["recovery"], _recovery_hash(body.code)):
        _failed(request, email)
        raise HTTPException(401, "That email and recovery code don't match.")
    _succeeded(request, email)
    code = new_recovery_code()
    with db() as con:
        con.execute("UPDATE users SET password = ?, recovery = ? WHERE id = ?",
                    (hash_password(password), _recovery_hash(code), user["id"]))
        con.execute("DELETE FROM sessions WHERE user_id = ?", (user["id"],))
        token = _start_session(con, user["id"])
    return {"token": token, "user": public(user), "recovery_code": code}


@router.post("/auth/sign-out")
def sign_out(request: Request):
    with db() as con:
        con.execute("DELETE FROM sessions WHERE token_hash = ?", (_sha(bearer(request)),))
    return {"ok": True}


@router.get("/me")
def me(request: Request):
    return public(current_user(request))


@router.patch("/me")
def update_me(body: Profile, request: Request):
    user = current_user(request)
    name = _name(body.name) if body.name is not None else user["name"]
    prefs = json.loads(user["prefs"])
    for k, v in (body.prefs or {}).items():
        if v not in PREFS.get(k, ()):
            raise HTTPException(400, f"Unknown setting: {k[:30]}")
        prefs[k] = v
    with db() as con:
        con.execute("UPDATE users SET name = ?, prefs = ? WHERE id = ?", (name, json.dumps(prefs), user["id"]))
    return public({**user, "name": name, "prefs": json.dumps(prefs)})


@router.post("/me/consent")
def set_consent(body: Consent, request: Request):
    user = current_user(request)
    if (body.check or body.history) and body.version != CONSENT_VERSION:
        raise HTTPException(409, "The terms have changed. Reload the app, then read them again.")
    now = consent_of(user["id"])
    check = now["check"] if body.check is None else body.check
    if body.history and not check:
        raise HTTPException(400, "Accept the Terms of Service first.")
    # Withdrawing the check withdraws saving too.
    history = check and (now["history"] if body.history is None else body.history)
    changes = [(k, v) for k, v in (("check", check), ("history", history)) if v != now[k]]
    if body.history is False and not now["history_asked"]:
        changes.append(("history", False))  # "Don't save" is an answer too
    with db() as con:
        _record_consent(con, user["id"], changes)
    return public(user)


def confirm_password(request: Request, password: str) -> dict:
    """Re-checks the password before a sensitive change, with the same limit as signing in."""
    user = current_user(request)
    _throttle(request, user["email"])
    if not check_password(password[:200], user["password"]):
        _failed(request, user["email"])
        raise HTTPException(403, "That isn't your current password.")
    _succeeded(request, user["email"])
    return user


@router.post("/me/password")
def change_password(body: ChangePassword, request: Request):
    password = _new_password(body.password)
    user = confirm_password(request, body.current)
    with db() as con:
        con.execute("UPDATE users SET password = ? WHERE id = ?", (hash_password(password), user["id"]))
        # Every other device has to sign in again.
        con.execute("DELETE FROM sessions WHERE user_id = ? AND token_hash != ?", (user["id"], _sha(bearer(request))))
    return {"ok": True}


@router.post("/me/recovery-code")
def renew_recovery_code(body: Confirm, request: Request):
    user = confirm_password(request, body.password)
    code = new_recovery_code()
    with db() as con:
        con.execute("UPDATE users SET recovery = ? WHERE id = ?", (_recovery_hash(code), user["id"]))
    return {"recovery_code": code}
