"""server.py for development: edits take effect without restarting it (run.ps1 dev and phone use this).

  * Accounts, history, costs, questions and server.py itself: the edited code is loaded beside the
    running app and swapped in, which takes about a second. The models stay in memory. If the edit
    has an error, it is printed and the last working version keeps running.
  * Model code (prototype/Daniel, the demo, recon3d) and .env: the server process is started again,
    models included.

The app's pages are reloaded by the Expo dev server, not by this.
Run from the repo root:  python "prototype/Daniel Expo/live.py"
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
AGAIN = 3  # the exit code that asks for a fresh process

# (folder, pattern). Kept in step with what server.py and guidance.py import and read.
LIGHT = [(HERE, "*.py"), (REPO / "genai", "**/*.py"), (REPO / "genai" / "rag" / "corpus", "*.txt"),
         (REPO / "cost", "**/*.py"), (REPO / "cost", "**/*.csv"), (REPO / "prototype" / "Brandon" / "backend", "**/*.py")]
HEAVY = [(REPO / "prototype" / "Daniel", "*.py"), (REPO / "models" / "classifier" / "demo" / "Daniel" / "Codex", "*.py"),
         (REPO / "recon3d", "*.py"), (REPO, ".env"), (HERE, "live.py")]


def snapshot(places) -> dict[Path, int]:
    found = {}
    for folder, pattern in places:
        for p in folder.glob(pattern):
            try:
                found[p] = p.stat().st_mtime_ns
            except OSError:  # deleted or being replaced
                pass
    return found


def changed(old: dict, new: dict) -> str:
    return ", ".join(sorted({p.name for p in old.keys() | new.keys() if old.get(p) != new.get(p)}))


def settled(places) -> dict[Path, int]:
    """Waits until nothing has been written for a moment, so a save of several files counts once."""
    now = snapshot(places)
    while True:
        time.sleep(0.4)
        later = snapshot(places)
        if later == now:
            return now
        now = later


def say(text: str) -> None:
    print(f"[live {time.strftime('%H:%M:%S')}] {text}", flush=True)


# ------------------------------------------------------------------ the server process
def load_server():
    """A fresh copy of server.py and the modules it uses. server.py reuses the loaded models."""
    folders = {folder for folder, _ in LIGHT}
    old = {}
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if name != "__main__" and file and folders & set(Path(file).parents):
            # The model code lives in other folders, so it is never dropped here.
            old[name] = sys.modules.pop(name)
    importlib.invalidate_caches()
    try:
        spec = importlib.util.spec_from_file_location("smilecheck_expo_server", HERE / "server.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    except BaseException:
        sys.modules.update(old)
        raise


class Swap:
    """Passes each request to the newest app. Requests already running finish on the one they began with."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] == "/api/live":  # how run.ps1 recognises this server
            await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": b'{"live": true}'})
            return
        await self.app(scope, receive, send)


def watch(swap: Swap, light: dict, heavy: dict) -> None:
    while True:
        time.sleep(0.7)
        if snapshot(HEAVY) != heavy:
            say(f"{changed(heavy, settled(HEAVY))} changed: starting again, with the models")
            os._exit(AGAIN)
        if snapshot(LIGHT) == light:
            continue
        now = settled(LIGHT)
        what, light = changed(light, now), now
        start = time.perf_counter()
        try:
            swap.app = load_server().app
            say(f"{what} changed: updated in {time.perf_counter() - start:.1f} s")
        except BaseException:  # noqa: BLE001 - whatever the edit broke, keep serving
            traceback.print_exc()
            say(f"{what} has an error (above). The last working version is still running.")


def exit_with_parent(pid: int) -> None:
    """Closing the window or stopping run.ps1 only ends the parent process, so follow it."""
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32")
        kernel.OpenProcess.restype = ctypes.c_void_p
        parent = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if parent:
            kernel.WaitForSingleObject(ctypes.c_void_p(parent), 0xFFFFFFFF)
    else:
        while os.getppid() == pid:
            time.sleep(1)
    os._exit(0)


def serve() -> None:
    import uvicorn

    sys.dont_write_bytecode = True  # a cached copy can hide two quick saves
    threading.Thread(target=exit_with_parent, args=(os.getppid(),), daemon=True).start()
    light, heavy = snapshot(LIGHT), snapshot(HEAVY)
    server = load_server()
    swap = Swap(server.app)
    host, port = server.address()
    server.banner(host, port)
    say("watching for changes")
    threading.Thread(target=watch, args=(swap, light, heavy), daemon=True).start()
    uvicorn.run(swap, host=host, port=port, log_level="warning", lifespan="off")


# ------------------------------------------------------------------ the process that keeps it going
def main() -> None:
    while True:
        before = snapshot(LIGHT + HEAVY)
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--serve"])
        code = child.wait()
        if code == 0:
            return
        if code != AGAIN:
            say("the server stopped (see above). It starts again when you save a change.")
            while snapshot(LIGHT + HEAVY) == before:
                time.sleep(0.7)
            settled(LIGHT + HEAVY)


if __name__ == "__main__":
    try:
        serve() if "--serve" in sys.argv else main()
    except KeyboardInterrupt:
        pass
