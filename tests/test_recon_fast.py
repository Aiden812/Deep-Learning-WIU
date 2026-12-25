"""The fast build: its plan, the switch between it and the thorough one, and its versions of the
surface maths against the ones in surface.py.
  server python:  python tests/test_recon_fast.py          (plan and switch)
  recon venv:     recon3d/.venv/Scripts/python tests/test_recon_fast.py    (maths, on the CPU)"""
import importlib.util
import queue
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from recon3d import config, jobstore, orchestrator  # noqa: E402

SERVER = importlib.util.find_spec("fastapi") is not None
SURFACE = importlib.util.find_spec("skimage") is not None and importlib.util.find_spec("open3d") is not None


def _built(d: Path, fast: bool, text: str):
    (d / "out").mkdir(exist_ok=True)
    (d / "out" / "mesh.glb").write_text(text)
    (d / "out" / "result.json").write_text("{}")
    (d / "progress.json").write_text('{"stages": {}}')
    jobstore.write_meta(d, status="done", mode="detailed", fast=fast, pipeline="fast" if fast else "surface",
                        finished_at=2.0 if fast else 1.0)


def test_plan():
    with tempfile.TemporaryDirectory() as td, patch.object(config, "surface_ready", lambda: True):
        d = Path(td)
        jobstore.write_meta(d, status="queued", mode="detailed", fast=True)
        assert orchestrator._plan(d)[1] is orchestrator.FAST_WEIGHTS
        assert orchestrator.pipeline_for({"fast": False}) == "surface"
        with patch.object(config, "surface_ready", lambda: False):
            assert orchestrator.pipeline_for({"fast": True}) == "splat"


def test_switch():
    if not SERVER:
        return
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from recon3d import service
    app = FastAPI()
    app.include_router(service._router)
    c = TestClient(app)
    with tempfile.TemporaryDirectory() as td, patch.object(config, "JOBS_ROOT", Path(td)), \
            patch.object(config, "surface_ready", lambda: True), patch.object(service, "_ensure_worker"):
        d = jobstore.new_job()
        (d / "video.mp4").write_bytes(b"video")
        go = lambda m: c.post(f"/api/recon/{d.name}/method", json={"method": m}).status_code   # noqa: E731
        state = lambda: c.get(f"/api/recon/{d.name}/status").json()                            # noqa: E731
        shown = lambda: (d / "out" / "mesh.glb").read_text()                                   # noqa: E731
        assert go("fast") == 409, "still queued"
        _built(d, True, "fast model")
        assert state()["methods"] == {"current": "fast", "ready": ["fast"], "can_build": True}
        assert go("fast") == 200 and shown() == "fast model"
        assert go("other") == 422

        assert go("detailed") == 200                    # not built yet: queued, the old one put aside
        assert state()["status"] == "queued" and not (d / "out" / "mesh.glb").exists() and (d / "video.mp4").exists()
        assert state()["methods"]["ready"] == ["fast"]
        jobstore.write_meta(d, status="failed", error="no")
        assert go("fast") == 200 and shown() == "fast model" and state()["status"] == "done"   # nothing lost
        assert state()["error"] is None and state()["finished_at"] == 2.0

        assert go("detailed") == 200
        _built(d, False, "detailed model")
        for m in ("fast", "detailed", "fast"):          # instant from now on
            assert go(m) == 200 and shown() == f"{m} model", m
            assert state()["status"] == "done" and state()["methods"] == {
                "current": m, "ready": ["detailed", "fast"], "can_build": True}
        (d / "video.mp4").unlink()
        assert go("detailed") == 200 and shown() == "detailed model", "needs no video"
        jobstore.remove(d / "kept")
        assert go("fast") == 404 and shown() == "detailed model", "no video to build from"
        assert c.post("/api/recon/000000000000/method", json={"method": "fast"}).status_code == 404


def test_failures_are_reported():
    """The real orchestrator with stand-in processes: a broken one ends both, with its own reason."""
    code = {"ok": "print(1)", "slow": "import time; time.sleep(60)",
            "bad": "import sys; print('ERROR: detect: no model', file=sys.stderr); sys.exit(1)"}
    for fast, detect, want in (("ok", "ok", ("lift", None)), ("slow", "bad", ("detect", "detect: no model")),
                               ("bad", "slow", ("poses", "detect: no model"))):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "logs").mkdir()
            real = orchestrator.subprocess.Popen

            def popen(cmd, **kw):
                jobstore.write_progress(d, "poses", 0, 1)
                return real([sys.executable, "-c", code[detect if "recon3d.stage_detect" in cmd else fast]], **kw)
            with patch.object(orchestrator.subprocess, "Popen", popen):
                assert orchestrator._run_fast(d, 30) == want, (fast, detect)


def test_warm_up():
    """Runs each part until nothing new is stored, once per setup, and steps aside for a job."""
    with tempfile.TemporaryDirectory() as td:
        cache = Path(td) / "cache"
        cache.mkdir()
        real, runs = orchestrator.subprocess.Popen, []

        def popen(cmd, **kw):
            part = cmd[-1]
            runs.append(part)
            if runs.count(part) < 3:
                (cache / f"{part}{len(runs)}").write_bytes(b"kernel")
            return real([sys.executable, "-c", "pass" if part != "bad" else "raise SystemExit(1)"], **kw)
        with patch.object(config, "CUDA_CACHE", cache), patch.object(config, "surface_ready", lambda: True), \
                patch.object(orchestrator, "_setup", lambda: "card 1"), \
                patch.object(orchestrator, "_queue", queue.Queue()), \
                patch.object(orchestrator.subprocess, "Popen", popen):
            assert orchestrator.warm() and runs == ["build"] * 3 + ["detect"] * 3, runs
            assert orchestrator.warm() and len(runs) == 6, "done once"
            with patch.object(orchestrator, "_setup", lambda: "card 1, new driver"):
                orchestrator._queue.put(Path(td))
                try:
                    assert orchestrator.warm() is False and len(runs) == 7, "a job comes first"
                finally:
                    orchestrator._queue.get()
                assert orchestrator.warm() and len(runs) > 7


def test_same_maths():
    if not SURFACE:
        return
    import torch
    from recon3d import quick, stage_surface, surface
    from test_recon_surface import K, _scene
    Es, D = _scene()
    rng = np.random.default_rng(0)
    D = np.stack([np.where(d > 0, d * (1 + rng.normal(0, 0.004, d.shape)), 0) for d in D]).astype(np.float32)
    ok = D > 0
    a, b = stage_surface.agreement(D, ok, [K] * len(D), Es), quick.agreement(D, ok, [K] * len(D), Es, device="cpu")
    # OpenCV rounds positions to 1/32 pixel, so a vote right at the limit may differ, but no way in particular
    for x, y, near in zip(a, b, (0.02, 5e-4)):
        diff = (x - y)[ok]
        assert (np.abs(diff) < near).mean() > 0.9 and abs(diff.mean()) < 1e-3, (np.abs(diff).mean(), diff.mean())

    W = np.stack([surface.edge_weight(d, d > 0) * (surface.view_cosine(d, K) > 0.2) for d in D]).astype(np.float32)
    v, f = quick.reconstruct(D, W, [K] * len(D), Es, 128, 20000, np.ones_like(D), device="cpu")
    r = np.linalg.norm(v, axis=1)
    assert abs(np.median(r) - 1) < 0.01 and np.abs(r - 1).max() < 0.05, (np.median(r), np.abs(r - 1).max())
    assert len(surface.boundary_loops(f)) == 1 and len(f) <= 20000

    nb = quick.Neighbours(f, len(v), "cpu")
    assert np.allclose(nb.taubin(v, 5).numpy(), surface.taubin(v, f, 5), atol=1e-6)
    s = rng.random(len(v))
    assert np.allclose(nb.smooth(s, 4).numpy()[:, 0], surface.smooth_field(f, len(v), s, 4), atol=1e-6)
    assert np.allclose(nb.relax(v, s, 6).numpy(), surface.relax(v, f, s, 6), atol=1e-6)
    bent = v + rng.normal(0, 0.01, v.shape)
    assert (nb.folded(torch.from_numpy(bent)).numpy() == surface.folded(bent, f)).mean() > 0.999


if __name__ == "__main__":
    for name, test in sorted(list(globals().items())):
        if name.startswith("test_"):
            test()
            print("ok", name)
