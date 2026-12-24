"""SmileCheck SG (Expo) server: the Expo web build plus the screening API, reachable on the LAN.

The API is prototype/Daniel/server.py's, imported rather than copied: the same /api/predict,
/api/meta and /api/health functions, so this app and the original page always run the same
models, thresholds, video handling and result combining. All of that server's environment
settings (PROTO_CLASSIFIER, VIDEO_MAX_FRAMES, DEMO_WEIGHTS, ...) apply here too.

What this file adds:
  * serves the exported web app (`npx expo export -p web` -> dist/) at /
  * listens on all interfaces (PROTO_HOST, default 0.0.0.0) so a phone running Expo Go on the
    same Wi-Fi can reach it; prototype/Daniel/server.py only listens on 127.0.0.1
  * allows cross-origin calls from localhost and private LAN addresses, so the web app also
    works from the Expo dev server (`npx expo start --web`, port 8081)
  * accounts (accounts.py), saved screenings (history.py), cost estimates and questions
    (guidance.py). Screening, costs, questions and 3D builds need a signed-in user.

Run from the repo root:  python "prototype/Daniel Expo/server.py"   (or run.bat)
While developing, live.py runs this and picks up edits without a restart.
"""

from __future__ import annotations

import importlib.util
import os
import socket
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import accounts  # noqa: E402
import guidance  # noqa: E402
import history  # noqa: E402

PROTO_SERVER = HERE.parent / "Daniel" / "server.py"
DIST = HERE / "dist"

# live.py loads this file again after an edit; the models it loaded the first time are kept.
proto = sys.modules.get("smilecheck_proto")
if proto is None:
    _spec = importlib.util.spec_from_file_location("smilecheck_proto", PROTO_SERVER)
    proto = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(proto)  # loads the classifier, mouth gate and detector once
    sys.modules["smilecheck_proto"] = proto

app = FastAPI(title="SmileCheck SG (Expo)", docs_url="/api/docs", openapi_url="/api/openapi.json")

# recon3d's stand-alone demo page has no sign-in, and /recon-demo/sample hands out the newest
# uploaded video. Both stay off unless PROTO_RECON_DEMO=1, which also opens /api/recon to that page.
RECON_DEMO = os.environ.get("PROTO_RECON_DEMO", "0").strip().lower() in {"1", "on", "true", "yes"}

# Everything under /api needs a signed-in user except these. The finished 3D viewer
# (/recon-assets/<job id>/) is loaded by a frame that can't send a token; its random id is the key.
PUBLIC_API = ("/api/health", "/api/meta", "/api/auth/", "/api/export/", "/api/docs", "/api/openapi.json")


@app.middleware("http")
async def guard(request, call_next):
    path = request.url.path
    if path.startswith("/recon-demo") and not RECON_DEMO:
        return JSONResponse({"detail": "The 3D demo page is off on this server."}, 404)
    # Checked here, before the body is read, so nobody can upload without signing in.
    is_public = path.startswith(PUBLIC_API) or (RECON_DEMO and path.startswith("/api/recon"))
    if path.startswith("/api") and not is_public and request.method != "OPTIONS":
        request.state.user = await run_in_threadpool(accounts.user_for, accounts.bearer(request))
        if not request.state.user:
            return JSONResponse({"detail": "Please sign in again."}, 401)
        if path.rstrip("/") == "/api/predict" and not (await run_in_threadpool(accounts.consent_of, request.state.user["id"]))["check"]:
            return JSONResponse({"detail": "You haven't accepted the Terms of Service yet. Try again to read them."}, 403)
    response = await call_next(request)
    if not path.startswith("/api"):
        response.headers["Cache-Control"] = "no-store"
    return response


# Browsers on this computer or the LAN (Expo dev server, or another device's browser). Expo Go
# itself sends no Origin header, so CORS doesn't apply to it. Added last, so it also covers 401s.
_LAN = r"(localhost|127\.0\.0\.1|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+)"
app.add_middleware(CORSMiddleware, allow_origin_regex=rf"https?://{_LAN}(:\d+)?",
                   allow_methods=["GET", "POST", "PATCH", "DELETE"], allow_headers=["*"])


def meta():
    return proto.meta() | {"features": guidance.FEATURES}


accounts.init()
app.add_api_route("/api/health", proto.health, methods=["GET"])
app.add_api_route("/api/meta", meta, methods=["GET"])
app.add_api_route("/api/predict", proto.predict, methods=["POST"])
app.include_router(accounts.router)
app.include_router(history.router)
app.include_router(guidance.router)

# 3D reconstruction (RECON=1 in the environment): the same recon3d endpoints the screening
# server exposes, mounted on this app too. proto.meta already reports it under "recon".
RECON_META = getattr(proto, "RECON_META", None)
if RECON_META:
    from recon3d import service as recon_service
    recon_service.attach(app)


class WebApp(StaticFiles):
    """The exported single-page app. Page links such as /history have no file of their own, so they
    get index.html and the app's router opens the page. Missing files and API paths stay 404."""

    async def get_response(self, path, scope):
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as e:
            clean = path.replace("\\", "/")
            if e.status_code != 404 or clean.startswith(("api/", "recon-")) or "." in clean.rsplit("/", 1)[-1]:
                raise
            return await super().get_response("index.html", scope)


if (DIST / "index.html").exists():
    app.mount("/", WebApp(directory=DIST, html=True), name="web")
else:
    @app.get("/", response_class=HTMLResponse)
    def no_build():
        return ("<!doctype html><meta charset=utf-8><title>SmileCheck SG</title>"
                "<body style='font-family:system-ui;padding:40px;max-width:640px'>"
                "<h1>The web app hasn't been built yet</h1>"
                "<p>The screening API is running. To serve the web app here, run this in "
                "<code>prototype/Daniel Expo</code>, then restart the server:</p>"
                "<pre>npm install\nnpx expo export -p web</pre>"
                "<p>Or use the dev server instead: <code>npx expo start --web</code>.</p>")


def lan_ip() -> str | None:
    """This computer's LAN address (the route to a private address; nothing is sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
        return None if ip.startswith("127.") else ip
    except OSError:
        return None


def address() -> tuple[str, int]:
    return os.environ.get("PROTO_HOST", "0.0.0.0"), int(os.environ.get("PROTO_PORT", "8713"))


def banner(host: str, port: int) -> None:
    demo = proto.demo
    if not proto.CLASSIFIER_DEFAULT:
        print(f"classifier: off (PROTO_CLASSIFIER=0) | detector only, flag box conf>={demo.DETECTOR.conf:.2f}")
    elif demo.TASK == "binary":
        print(f"classifier: {demo.BACKBONE} issue gate on {demo.DEVICE} | flag p(issue)>={demo.ABSTAIN_THRESHOLD:.2f}")
    else:
        print(f"classifier: {demo.BACKBONE} ({len(demo.CLASSES)} classes) on {demo.DEVICE}")
    print("mouth gate: " + ("on" if demo.GATE else f"off ({demo.GATE_ERROR or 'DEMO_MOUTH_GATE=0'})"))
    print("detector: " + (f"on ({demo.DETECTOR.run}, conf>={demo.DETECTOR.conf:.2f})" if demo.DETECTOR
                          else f"off ({demo.DETECTOR_ERROR or 'DEMO_DETECTOR=0'})"))
    print("web app: " + ("dist/ (exported build)" if (DIST / "index.html").exists()
                         else "not built (run `npx expo export -p web` in prototype/Daniel Expo)"))
    if RECON_META:
        print(f"recon3d: on ({RECON_META['trainer']} trainer, LiDAR zip accepted)")
    print(f"accounts and history: {accounts.USERDATA}")
    print(f"SmileCheck SG: http://127.0.0.1:{port}")
    ip = lan_ip() if host == "0.0.0.0" else None
    if ip:
        print(f"On your network (phones, Expo Go): http://{ip}:{port}")


if __name__ == "__main__":
    import uvicorn

    host, port = address()
    banner(host, port)
    uvicorn.run(app, host=host, port=port, log_level="warning")
