"""mesh_ray — numpy Möller–Trumbore ray casting against the V2 TSDF mesh.

stage_lift prefers this over depth-map unprojection: a detection's pixels cast
rays into the ACTUAL reconstructed surface, so the 3D points it fits are real
surface hits even when no depth map exists (video-only jobs). No new
dependencies; triangles are processed in chunks so memory stays bounded.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .tools.filter_ply_by_mesh import read_ply


def load_mesh(path: Path):
    """Return (triangles (F,3,3) float64) or None when the ply has no faces."""
    v, f = read_ply(Path(path))
    if f is None or len(f) == 0:
        return None
    verts = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    return verts[f.astype(np.int64)]


_scene: tuple = (None, None)


def _embree(tri, origins, dirs):
    """The same answer from Open3D in a fraction of the time, or None when it isn't installed."""
    global _scene
    try:
        import open3d as o3d
    except ImportError:
        return None
    if _scene[0] is not tri:
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.core.Tensor(tri.reshape(-1, 3).astype(np.float32)),
                         o3d.core.Tensor(np.arange(len(tri) * 3, dtype=np.uint32).reshape(-1, 3)))
        _scene = (tri, sc)
    rays = np.concatenate([origins, dirs], 1).astype(np.float32)
    t = _scene[1].cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().astype(np.float64)
    return t, np.isfinite(t)


def ray_cast(tri: np.ndarray, origins: np.ndarray, dirs: np.ndarray,
             chunk: int = 20000):
    """origins/dirs (P,3) world space -> (t (P,) nearest hit distance along the
    RAY (inf if none), hit (P,) bool). dirs need not be normalised (t is in
    units of |dir|; normalise before calling to get metric t)."""
    fast = _embree(tri, origins, dirs)
    if fast is not None:
        return fast
    P = origins.shape[0]
    t_best = np.full(P, np.inf, np.float64)
    e1_all = tri[:, 1] - tri[:, 0]
    e2_all = tri[:, 2] - tri[:, 0]
    area2 = np.linalg.norm(np.cross(e1_all, e2_all), axis=1)  # 2*triangle area
    eps = 1e-12 * np.maximum(area2, 1e-12)                     # relative parallel test
    for s in range(0, tri.shape[0], chunk):
        e1 = e1_all[s:s + chunk]          # (F,3)
        e2 = e2_all[s:s + chunk]
        v0 = tri[s:s + chunk, 0]          # (F,3)
        h = np.cross(dirs[:, None, :], e2[None, :, :])         # (P,F,3)
        a = np.einsum("pfk,fk->pf", h, e1)
        par = eps[s:s + chunk][None, :]
        parallel = np.abs(a) <= par
        a_safe = np.where(parallel, 1.0, a)
        o_v0 = origins[:, None, :] - v0[None, :, :]            # (P,F,3)
        u = np.einsum("pfk,pfk->pf", o_v0, h) / a_safe
        q = np.cross(o_v0, e1[None, :, :])                     # (P,F,3)
        v = np.einsum("pfk,pfk->pf", dirs[:, None, :], q) / a_safe
        t = np.einsum("pfk,fk->pf", o_v0, np.cross(e1, e2)) / a_safe
        ok = (~parallel) & (u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
        t_best = np.minimum(t_best, np.where(ok, t, np.inf).min(axis=1))
    hit = np.isfinite(t_best)
    return t_best, hit


def camera_rays(cam, uv: np.ndarray):
    """World-space ray origins+dirs for pixel coords uv (P,2) under a COLMAP
    camera dict (qvec w2c, tvec, fx/fy/cx/cy). Dirs normalised."""
    from . import geometry
    R = geometry.quat_wxyz_to_matrix(cam["qvec"])          # world->cam
    Rt = R.T
    center = -Rt @ np.asarray(cam["tvec"], np.float64)     # camera centre in world
    xd = np.stack([(uv[:, 0] - cam["cx"]) / cam["fx"], (uv[:, 1] - cam["cy"]) / cam["fy"]], 1)
    x = xd
    for _ in range(8 if cam.get("k1") else 0):   # undo the lens' radial term: xd = x (1 + k1 r^2)
        x = xd / (1 + cam["k1"] * (x ** 2).sum(1, keepdims=True))
    d = np.concatenate([x, np.ones((len(uv), 1))], 1)
    d = d @ R                                              # cam->world (R^T·d)
    n = np.linalg.norm(d, axis=1, keepdims=True)
    return np.tile(center, (len(uv), 1)), d / np.maximum(n, 1e-12)
