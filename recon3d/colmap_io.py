"""Unified camera model + COLMAP text-format I/O shared by all stages.

Every stage talks through two files in <job>/out/:
  cameras.json  {"scale_source": "metric"|"arbitrary", "backend": "arkit"|"colmap",
                 "frames": [{"id", "file", "width", "height", "fx", "fy", "cx", "cy",
                             "qvec": [w,x,y,z], "tvec": [x,y,z], "depth": "depth/0000.png"|null,
                             "secs": float|null}, ...]}  (capture order)
  points.ply    binary-little-endian vertex cloud (x y z red green blue uchar) — Gaussian init
Both are also written as COLMAP txt/ (cameras.txt, images.txt, points3D.txt) for Brush and
for eyeballing in COLMAP GUI.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np


def write_cameras_json(path: Path, frames: list[dict], scale_source: str, backend: str) -> None:
    assert scale_source in ("metric", "arbitrary")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"scale_source": scale_source, "backend": backend,
                                "frames": frames}, indent=1), encoding="utf-8")


def read_cameras_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------- COLMAP text model ----------

def write_colmap_txt(colmap_dir: Path, frames: list[dict],
                     points_xyz: np.ndarray | None, points_rgb: np.ndarray | None) -> None:
    """One PINHOLE camera shared by all frames; images carry world->camera q,t."""
    colmap_dir.mkdir(parents=True, exist_ok=True)
    fx, fy, cx, cy = (frames[0]["fx"], frames[0]["fy"], frames[0]["cx"], frames[0]["cy"])
    same_intrinsics = all(
        f["fx"] == fx and f["fy"] == fy and f["cx"] == cx and f["cy"] == cy and
        f["width"] == frames[0]["width"] and f["height"] == frames[0]["height"] for f in frames)
    w, h = frames[0]["width"], frames[0]["height"]
    with open(colmap_dir / "cameras.txt", "w", encoding="utf-8") as f:
        if same_intrinsics:
            f.write("# camera_id model width height params\n")
            f.write(f"1 PINHOLE {w} {h} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}\n")
        else:  # ARKit intrinsics drift slightly per frame: one camera per image
            for i, fr in enumerate(frames):
                f.write(f"{i + 1} PINHOLE {fr['width']} {fr['height']} "
                        f"{fr['fx']:.6f} {fr['fy']:.6f} {fr['cx']:.6f} {fr['cy']:.6f}\n")
    # 2D points must be listed per image for the file set to load; points3D ids stay -1
    # (the points come from the init cloud we hand the trainer directly).
    with open(colmap_dir / "images.txt", "w", encoding="utf-8") as f:
        for i, fr in enumerate(frames):
            q, t = fr["qvec"], fr["tvec"]
            cam_id = i + 1 if not same_intrinsics else 1
            f.write(f"{i + 1} {q[0]:.10f} {q[1]:.10f} {q[2]:.10f} {q[3]:.10f} "
                    f"{t[0]:.10f} {t[1]:.10f} {t[2]:.10f} {cam_id} {Path(fr['file']).name}\n")
            f.write("\n")  # empty 2D points line
    with open(colmap_dir / "points3D.txt", "w", encoding="utf-8") as f:
        f.write("# point3D_id x y z r g b error image_list point2D_list\n")
        if points_xyz is not None and len(points_xyz):
            xyz = np.asarray(points_xyz, dtype=np.float64)
            rgb = np.asarray(points_rgb, dtype=np.uint8)
            for pid, ((x, y, z), (r, g, b)) in enumerate(zip(xyz, rgb), start=1):
                f.write(f"{pid} {x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)} 0.0 -1 []\n")


# ---------- PLY point cloud ----------

_PLY_HEADER = ("ply\nformat binary_little_endian 1.0\ncomment recon3d init cloud\n"
               "element vertex {n}\n"
               "property float x\nproperty float y\nproperty float z\n"
               "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")


def write_points_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    xyz = np.asarray(xyz, dtype="<f4")
    rgb = np.asarray(rgb, dtype=np.uint8)
    rec = np.zeros(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                    ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    rec["r"], rec["g"], rec["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(_PLY_HEADER.format(n=len(xyz)).encode("ascii"))
        f.write(rec.tobytes())


def read_points_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Minimal reader for the header shape above (also fine for original-3DGS vertex clouds —
    only x/y/z/red/green/blue are required, extra properties are skipped)."""
    with open(path, "rb") as f:
        n = 0
        props: list[tuple[str, str]] = []
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                kind, name = line.split()[1], line.split()[2]
                props.append((name, kind))
            elif line == "end_header":
                break
        fmts = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4",
                "uchar": "u1"}
        dt = np.dtype([(nm, fmts[k]) for nm, k in props])
        data = np.frombuffer(f.read(n * dt.itemsize), dtype=dt, count=n)
    return (np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64),
            np.stack([data["red"], data["green"], data["blue"]], axis=1).astype(np.uint8))


# ---------- ARKit bundle manifest ----------

def read_arkit_manifest(job_dir: Path) -> list[dict]:
    """manifest.jsonl written by the mouth-lidar iOS module; one entry per recorded frame:
    {"i", "secs", "color", "depth", "pose": 16 floats row-major 4x4 camera->world (ARKit),
     "intrinsics": {"fx","fy","cx","cy","width","height"}, "tracking": "normal"|...}"""
    import json
    p = job_dir / "arkit" / "manifest.jsonl"
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
