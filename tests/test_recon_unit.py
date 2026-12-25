"""CPU tests for recon3d — run with the SERVER interpreter, no GPU/venv needed:

    python -m pytest tests/test_recon_unit.py -q          (or)
    python tests/test_recon_unit.py                       (self-runner)

Covers: pose math (quaternion round-trip, ARKit->COLMAP conversion, projection/unprojection
round-trip), IoU, pixel sampling, OBB fitting, angle spread, the 2D tracker, and an
end-to-end synthetic ARKit job: stage_extract -> stage_poses(arkit) -> [fabricated train
outputs] -> stage_lift, all through `python -m recon3d.stage_*` subprocesses so the CLI
contracts are exercised too.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from recon3d import colmap_io, geometry  # noqa: E402


def _rng(seed=0):
    return np.random.default_rng(seed)


# ---------------------------------------------------------------- unit: geometry

def test_quat_roundtrip():
    rng = _rng(1)
    for _ in range(50):
        # random rotation via QR
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q *= np.sign(np.diag(r))[:, None]
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        qq = geometry.quat_wxyz_from_matrix(q)
        assert abs(np.linalg.norm(qq) - 1) < 1e-9
        back = geometry.quat_wxyz_to_matrix(qq)
        assert np.allclose(back, q, atol=1e-8), (qq, back, q)


def test_arkit_to_colmap_pose():
    """A camera at p looking at the origin: ARKit c2w -> COLMAP must put the camera center
    at p and an on-axis world point at (0, 0, dist) in camera coords."""
    p = np.array([0.10, 0.03, 0.06])
    forward = -p / np.linalg.norm(p)                    # OpenGL cam looks along -Z_cam
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    r_c2w = np.stack([right, up, -forward], axis=1)     # columns: X, Y, Z of ARKit cam frame
    c2w = np.eye(4)
    c2w[:3, :3] = r_c2w
    c2w[:3, 3] = p
    q, t = geometry.arkit_c2w_to_colmap(c2w)
    assert np.allclose(geometry.cam_center(q, t), p, atol=1e-9)
    dist = np.linalg.norm(p) * 0.5                      # a point on the view axis, half-way
    # OpenCV convention after the flip: looks along +Z_cv; Z_cv axis in world = -Z_arkit col
    axis_world = -r_c2w[:, 2]
    w = p + axis_world * dist
    x_cam = geometry.quat_wxyz_to_matrix(q) @ w + np.asarray(t)
    assert np.allclose(x_cam, [0, 0, dist], atol=1e-9), x_cam


def test_unproject_roundtrip():
    rng = _rng(2)
    q = geometry.quat_wxyz_from_matrix(np.linalg.qr(rng.normal(size=(3, 3)))[0])
    t = rng.normal(size=3) * 0.05
    fx = fy = 800.0
    cx, cy = 320.0, 240.0
    pc = rng.normal(size=(20, 3)) * 0.1 + np.array([0, 0, 0.4])   # points 40 cm ahead
    R = geometry.quat_wxyz_to_matrix(q)
    w = (pc - t) @ R                                              # world pts giving those cam pts
    pc_check = w @ R.T + t
    assert np.allclose(pc_check, pc, atol=1e-9)
    assert (pc_check[:, 2] > 0.05).all()
    pc = pc_check
    u = fx * pc[:, 0] / pc[:, 2] + cx
    v = fy * pc[:, 1] / pc[:, 2] + cy
    back = geometry.unproject_pixels(u, v, pc[:, 2], fx, fy, cx, cy, q, t)
    assert np.allclose(back, w, atol=1e-7), back - w


def test_iou_values():
    assert geometry.iou([0, 0, 1, 1], [0, 0, 1, 1]) == 1.0
    assert geometry.iou([0, 0, 1, 1], [2, 0, 3, 1]) == 0.0
    assert geometry.iou([0, 0, 1, 1], [0, 2, 1, 3]) == 0.0      # disjoint in Y only
    assert abs(geometry.iou([0, 0, 1, 1], [0.5, 0, 1.5, 1]) - 1 / 3) < 1e-12
    assert geometry.iou([0, 0, 1, 1], [0.25, 0.25, 0.5, 0.5]) == 0.0625  # contained


def test_pixels_in_box():
    u, v = geometry.pixels_in_box([0.2, 0.3, 0.4, 0.6], 200, 100, 400)
    assert len(u) == 400 == len(v)
    assert u.min() >= 0.2 * 200 - 1e-9 and u.max() <= 200 - 1
    assert v.min() >= 0.3 * 100 - 1e-9 and v.max() <= 100 - 1


def test_fit_obb():
    rng = _rng(3)
    # thin slab elongated along world +z, tilted 30 deg about x
    p = rng.normal(size=(500, 3)) * [0.002, 0.004, 0.030]
    ang = math.radians(30)
    rx = np.array([[1, 0, 0], [0, math.cos(ang), -math.sin(ang)],
                   [0, math.sin(ang), math.cos(ang)]])
    p = p @ rx.T + [0.01, 0.02, 0.03]
    obb = geometry.fit_obb(p)
    assert np.allclose(obb["center"], p.mean(0), atol=1e-9)
    longest = obb["axes"][:, 0]
    expected = rx @ np.array([0, 0, 1.0])
    assert abs(abs(longest) @ abs(expected)) > 0.98 or \
        np.allclose(np.abs(longest), np.abs(expected), atol=0.05)
    assert obb["half"][0] > 3 * obb["half"][2]          # variance ordering respected
    c = geometry.obb_corners(obb["center"], obb["half"], obb["axes"])
    assert c.shape == (3, 8)
    # corners are the extremes of the box: rotating them back to axes frame gives +-half
    local = (c - np.array(obb["center"])[:, None]).T @ obb["axes"]
    assert np.allclose(np.abs(local), np.array(obb["half"]), atol=1e-9)


def test_angle_bins():
    t = np.zeros(3)
    ring = np.stack([np.cos(np.linspace(0, 2 * np.pi, 16, endpoint=False)),
                     np.zeros(16), np.sin(np.linspace(0, 2 * np.pi, 16, endpoint=False))], 1)
    assert geometry.angle_bins(ring, t) >= 8
    assert geometry.angle_bins(np.tile([0.3, 0, 0.0], (10, 1)), t) == 1


# ---------------------------------------------------------------- unit: tracker

def _box(cls, x, conf=0.8):
    return {"class": cls, "display_name": cls, "conf": conf,
            "box": [x, 0.4, x + 0.1, 0.6], "confident": True}


def test_tracks_chain_and_classes():
    from recon3d import stage_lift
    # one calculus blob drifting right across 5 frames; one ulcer only in 2 frames
    det = {"conf": 0.4, "frames": []}
    for i in range(5):
        det["frames"].append({"i": i, "file": f"f{i}.jpg",
                              "boxes": [_box("Caries", 0.1 + 0.02 * i)]})
    for i in (0, 1):
        det["frames"][i]["boxes"].append(_box("Mouth_Ulcer", 0.7))
    tracks = stage_lift._tracks(det, min_views=3)
    assert len(tracks) == 1
    assert len(tracks[0]) == 5
    # same geometry but alternating class must NOT chain
    det2 = json.loads(json.dumps(det))
    for k, fr in enumerate(det2["frames"]):
        fr["boxes"][0]["class"] = "Caries" if k % 2 == 0 else "Calculus"
    assert all(len(tr) < 5 for tr in stage_lift._tracks(det2, min_views=2))


# ------------------------------------------------- integration: synthetic ARKit job

def _c2w_arc(i, n, radius=0.16):
    a = -0.5 + i / max(n - 1, 1)                       # partial orbit, radians-ish
    p = np.array([radius * math.sin(a), 0.01, radius * math.cos(a)])
    forward = -p / np.linalg.norm(p)
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    m = np.eye(4)
    m[:3, :3] = np.stack([right, up, -forward], axis=1)
    m[:3, 3] = p
    return m


def _write_png16(path: Path, arr: np.ndarray):
    import struct as st
    import zlib
    h, w = arr.shape
    raw = b"".join(b"\x00" + arr[r].astype(">u2").tobytes() for r in range(h))

    def chunk(tag, data):
        return (st.pack(">I", len(data)) + tag + data
                + st.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", st.pack(">IIBBBBB", w, h, 16, 0, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw)))
        f.write(chunk(b"IEND", b""))


def test_arkit_pipeline_end_to_end():
    import cv2
    n = 8
    with tempfile.TemporaryDirectory() as td:
        job = Path(td)
        (job / "arkit").mkdir()
        man = job / "arkit" / "manifest.jsonl"
        rng = _rng(4)
        lines = []
        for i in range(n):
            img = (rng.normal(120, 30, (96, 128, 3))).clip(0, 255).astype(np.uint8)
            # a bright blob at the centre: something for the fake "detector" to hit
            img[40:56, 56:72] = 255
            cv2.imwrite(str(job / "arkit" / f"c{i}.jpg"), img)
            dep = np.full((48, 64), 60, np.uint16)       # 60 mm plane
            _write_png16(job / "arkit" / f"d{i}.png", dep)
            lines.append(json.dumps({
                "i": i, "secs": 0.1 * i, "color": f"c{i}.jpg", "depth": f"d{i}.png",
                "pose": (np.linalg.inv(np.eye(4)) @ _c2w_arc(i, n)).reshape(-1).tolist(),
                "intrinsics": {"fx": 100, "fy": 100, "cx": 64, "cy": 48,
                               "width": 128, "height": 96},
                "depth_intrinsics": {"fx": 50, "fy": 50, "cx": 32, "cy": 24,
                                     "width": 64, "height": 48},
                "tracking": "normal"}))
        man.write_text("\n".join(lines), encoding="utf-8")
        _run_stage("recon3d.stage_extract", job)
        cams = colmap_io.read_cameras_json(job / "out" / "cameras.json") \
            if (job / "out" / "cameras.json").exists() else None
        assert cams is None  # extract does not pose; poses does
        _run_stage("recon3d.stage_poses", job)
        cams = colmap_io.read_cameras_json(job / "out" / "cameras.json")
        assert cams["backend"] == "arkit" and cams["scale_source"] == "metric"
        assert len(cams["frames"]) == n
        pm = json.loads((job / "out" / "pose_metrics.json").read_text())
        assert pm["registered_frac"] == 1.0 and pm["init_points"] > 500
        pts, cols = colmap_io.read_points_ply(job / "out" / "points.ply")
        assert len(pts) > 500 and cols.max() <= 255
        # camera centers ~ on the fixture radius, metric units (fixture p has y=0.01)
        cs = np.array([geometry.cam_center(f["qvec"], f["tvec"]) for f in cams["frames"]])
        assert np.allclose(np.linalg.norm(cs, axis=1), math.hypot(0.16, 0.01), atol=1e-6)
        # COLMAP txt mirror loads structurally
        imgs = (job / "out" / "colmap" / "images.txt").read_text().splitlines()
        assert len([l for l in imgs if not l.startswith("#")]) == 2 * n  # pose + empty points line

        # Preview publishes these actual registered points without running training.
        _run_stage("recon3d.stage_preview", job)
        preview = json.loads((job / "out" / "result.json").read_text())
        assert preview["mode"] == "preview" and preview["representation"] == "point_cloud"
        assert preview["point_count"] == len(pts) and preview["boxes"] == []
        assert not (job / "out" / "model.ply").exists()

        # --- fabricate train outputs, then run the real lift stage -----------------
        (job / "detect_boxes.json").write_text(json.dumps({"conf": 0.4, "frames": [
            {"i": i, "file": f["file"],
             "boxes": [_box("Caries", 0.40)]}           # centre-ish box, all frames
            for i, f in enumerate(cams["frames"])]}), encoding="utf-8")
        (job / "out" / "depth").mkdir(parents=True, exist_ok=True)
        for f in cams["frames"]:                        # constant 60 mm render depth
            stem = Path(f["file"]).stem
            np.save(job / "out" / "depth" / f"{stem}.npy",
                    np.full((f["height"], f["width"]), 0.06, np.float16))
        (job / "out" / "metrics.json").write_text(json.dumps(
            {"backend": "arkit", "trainer": "gsplat", "registered_frac": 1.0}),
            encoding="utf-8")
        _write_mini_3dgs_ply(job / "out" / "model.ply", pts[:200], cols[:200])
        _run_stage("recon3d.stage_lift", job)
        res = json.loads((job / "out" / "result.json").read_text())
        assert res["status"] == "done" and len(res["boxes"]) >= 1
        b = res["boxes"][0]
        assert b["class"] == "Caries" and b["n_views"] == n and b["metric"] is True
        assert len(b["center"]) == 3 and len(b["half_extents"]) == 3 and len(b["quat"]) == 4
        span = 2 * np.array(b["half_extents"])
        assert span.max() <= config_box_max() + 1e-6    # metric clamp honoured
        # lifted centre sits near where the constant-depth plane intersects the view axis
        assert np.linalg.norm(b["center"]) < 0.2
        # boxes.json + per-gaussian anomaly attribute exist
        bj = json.loads((job / "out" / "boxes.json").read_text())
        assert bj["scale_source"] == "metric"
        head = (job / "out" / "model.ply").open("rb").read(2048)
        assert b"property float anomaly" in head.split(b"end_header\n")[0]


def config_box_max():
    from recon3d import config
    return config.BOX_MAX_M


# ---------------------------------------------------------------- unit: mesh ray

def test_mesh_ray_and_camera_rays():
    from recon3d import mesh_ray
    # unit quad at z=1 facing origin (two triangles), enlarged to [-2,3]² so
    # every test pixel's ray lands well inside
    quad = np.array([[[-2., -2., 1.], [3., -2., 1.], [3., 3., 1.]],
                     [[-2., -2., 1.], [3., 3., 1.], [-2., 3., 1.]]])
    o = np.array([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [5., 5., 5.]])
    d = np.array([[0., 0., 1.], [0.2, 0.2, 1.], [1., 1., -1.]])  # 3rd: (6,6,0) misses xy span
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    t, hit = mesh_ray.ray_cast(quad, o, d)
    assert hit[0] and hit[1] and not hit[2]  # (5,5,5)↓ misses the quad's xy span
    assert math.isclose(t[0], 1.0, rel_tol=1e-9)
    p = o[1] + d[1] * t[1]  # slanted ray hits at z=1 too
    assert math.isclose(p[2], 1.0, rel_tol=1e-9)
    # camera_rays: intersection with z=1 plane must equal unproject_pixels at z=1
    from recon3d import geometry
    q = geometry.quat_wxyz_from_matrix(np.eye(3))
    cam = {"qvec": q.tolist(), "tvec": [0.0, 0.0, 0.0],
           "fx": 500.0, "fy": 500.0, "cx": 240.0, "cy": 320.0,
           "width": 480, "height": 640}
    uv = np.array([[120.0, 200.0], [240.0, 320.0], [400.0, 500.0]])
    origins, dirs = mesh_ray.camera_rays(cam, uv)
    assert np.allclose(origins, 0, atol=1e-9)
    up = geometry.unproject_pixels(uv[:, 0], uv[:, 1], np.ones(3), 500., 500.,
                                   240., 320., q, np.zeros(3))
    t2, hit2 = mesh_ray.ray_cast(quad, origins, dirs)
    assert hit2.all()
    p2 = origins + dirs * t2[:, None]
    assert np.allclose(p2, up, atol=1e-6)



def _write_mini_3dgs_ply(path: Path, pts: np.ndarray, cols: np.ndarray):
    n = len(pts)
    props = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)]
             + [f"f_rest_{i}" for i in range(45)] + ["opacity"]
             + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    rec = np.zeros(n, dtype=[(p, "<f4") for p in props])
    rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    header = ("ply\nformat binary_little_endian 1.0\ncomment 3DGS recon3d\n"
              f"element vertex {n}\n" + "".join(f"property float {p}\n" for p in props)
              + "end_header\n")
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(rec.tobytes())


def test_retry_and_discard():
    """A failed build starts again from its own upload, and a discarded one is never run or served."""
    import asyncio
    from recon3d import config, jobstore, orchestrator, service
    old = config.JOBS_ROOT, orchestrator.start_worker
    with tempfile.TemporaryDirectory() as tmp:
        config.JOBS_ROOT = Path(tmp)
        orchestrator.start_worker = lambda: None
        try:
            job = jobstore.new_job()
            (job / "video.mp4").write_bytes(b"video")
            (job / "out" / "points.ply").write_bytes(b"half done")
            (job / "progress.json").write_text("{}")
            jobstore.write_meta(job, status="running", mode="detailed")
            jobstore.pin(job.name)
            orchestrator._recovered = False
            orchestrator.fail_interrupted()
            assert jobstore.read_meta(job)["error"].startswith("interrupted")
            queued = orchestrator._queue.qsize()
            for _ in range(2):   # the second tap changes nothing
                assert asyncio.run(service.recon_retry(job.name)) == {"job_id": job.name}
            assert orchestrator._queue.qsize() == queued + 1
            meta = jobstore.read_meta(job)
            assert meta["status"] == "queued" and meta["error"] is None and meta["mode"] == "detailed"
            assert (job / "video.mp4").read_bytes() == b"video" and (job / jobstore.KEEP).exists()
            assert not (job / "out" / "points.ply").exists() and not (job / "progress.json").exists()
            jobstore.discard(job.name)
            assert job.exists() and jobstore.job_dir(job.name) is None
            orchestrator._recovered = False
            orchestrator.fail_interrupted()   # what the next start does
            assert not job.exists()
        finally:
            config.JOBS_ROOT, orchestrator.start_worker = old


def _run_stage(module: str, job: Path):
    r = subprocess.run([sys.executable, "-m", module, "--job", str(job)],
                       cwd=str(REPO), capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"{module} failed:\n{r.stdout}\n{r.stderr}"
    return r


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:
                fails += 1
                import traceback
                print(f"FAIL {name}: {e}")
                traceback.print_exc()
    sys.exit(1 if fails else 0)
