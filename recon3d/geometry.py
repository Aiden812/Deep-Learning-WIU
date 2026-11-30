"""Geometry shared by stages and tests: pose conversions, back-projection, OBB fitting.

Conventions: COLMAP/OpenCV — a pose stored as (qvec wxyz, tvec) maps WORLD -> CAMERA:
    x_cam = R(q) @ x_world + t.   Camera center in world = -R^T t.
ARKit gives camera->world in a right-handed, -Z-forward (OpenGL) frame; OpenCV is +Z-forward,
so C2W_opencv = C2W_arkit @ diag(1, -1, -1, 1).
"""
from __future__ import annotations

import numpy as np


# ---------- rotations / poses ----------

def quat_wxyz_to_matrix(q) -> np.ndarray:
    """Unit quaternion (w,x,y,z) -> 3x3 rotation matrix."""
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n == 0:
        raise ValueError("zero quaternion")
    w, x, y, z = q / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def quat_wxyz_from_matrix(m: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> unit quaternion (w,x,y,z) (Shepperd's method, branch on the max)."""
    m = np.asarray(m, dtype=np.float64)
    tr = m.trace()
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def arkit_c2w_to_colmap(c2w_arkit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ARKit 4x4 camera->world (OpenGL frame) -> COLMAP (qvec wxyz, tvec) world->camera."""
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    c2w = np.asarray(c2w_arkit, dtype=np.float64) @ flip
    if not np.allclose(c2w[3], [0, 0, 0, 1]):
        raise ValueError("not an affine 4x4 pose")
    r_c2w, t_c2w = c2w[:3, :3], c2w[:3, 3]
    r_w2c = r_c2w.T
    return quat_wxyz_from_matrix(r_w2c), -r_w2c @ t_c2w


def w2c_matrix(qvec, tvec) -> np.ndarray:
    """(qvec, tvec) world->camera as a 4x4."""
    m = np.eye(4)
    m[:3, :3] = quat_wxyz_to_matrix(qvec)
    m[:3, 3] = np.asarray(tvec, dtype=np.float64)
    return m


def cam_center(qvec, tvec) -> np.ndarray:
    return -quat_wxyz_to_matrix(qvec).T @ np.asarray(tvec, dtype=np.float64)


# ---------- back-projection ----------

def unproject_pixels(u: np.ndarray, v: np.ndarray, depth: np.ndarray,
                     fx: float, fy: float, cx: float, cy: float,
                     qvec, tvec) -> np.ndarray:
    """Pinhole back-projection of pixel rays (u, v, depth[meters]) into world points (N,3).

    depth is the along-the-ray-Z depth in CAMERA coordinates (what both COLMAP-style depth
    maps and ARKit depth give)."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    d = np.asarray(depth, dtype=np.float64)
    x = (u - cx) / fx * d
    y = (v - cy) / fy * d
    pts_cam = np.stack([x, y, d], axis=-1)
    r_w2c = quat_wxyz_to_matrix(qvec)
    t = np.asarray(tvec, dtype=np.float64)
    return (pts_cam - t) @ r_w2c  # R^T (p - t) == p @ R - ... ; shapes: (N,3)@(3,3)


def pixels_in_box(box01, w: int, h: int, max_samples: int = 400,
                  rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Random pixel centres inside a normalised box [x1,y1,x2,y2] (detector format)."""
    rng = rng or np.random.default_rng(0)
    x1, y1, x2, y2 = (float(b) for b in box01)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    u = rng.uniform(max(x1 * w, 0), min(x2 * w, w - 1), max_samples)
    v = rng.uniform(max(y1 * h, 0), min(y2 * h, h - 1), max_samples)
    return u, v


# ---------- clustering / oriented boxes ----------

def fit_obb(points: np.ndarray, sigma: float = 2.0) -> dict:
    """PCA oriented bounding box: center (3), half (3), quat_wxyz (4) (columns = axes).

    Axes are sorted by descending explained variance; the quaternion is built from the axis
    matrix (det corrected) so [0,0,0,1] means axis-aligned."""
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 4:
        raise ValueError("need >= 4 points for an OBB")
    center = p.mean(axis=0)
    cov = np.cov((p - center).T)
    vals, vecs = np.linalg.eigh(cov)          # ascending
    order = np.argsort(vals)[::-1]            # descending variance
    vecs, vals = vecs[:, order], np.maximum(vals[order], 0.0)
    if np.linalg.det(vecs) < 0:
        vecs[:, 2] = -vecs[:, 2]
    half = np.clip(sigma * np.sqrt(vals), 1e-4, None)
    return {"center": center, "half": half, "axes": vecs, "quat": quat_wxyz_from_matrix(vecs)}


def obb_corners(center, half, axes) -> np.ndarray:
    """8 corners (3,8): column order matches Box3Geometry convention used by the viewer."""
    c = np.asarray(center)
    s = np.asarray(half)
    out = np.stack([c + axes @ (s * np.array(sx)) for sx in
                    [(1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1),
                     (-1, 1, 1), (-1, 1, -1), (-1, -1, 1), (-1, -1, -1)]])
    return out.T


def angle_bins(cam_centers: np.ndarray, target: np.ndarray, bins: int = 8) -> int:
    """Rough angular coverage of a target from the camera centres: number of occupied
    longitude/latitude bins. A box seen from one spot scores low even with many frames."""
    dirs = np.asarray(cam_centers, dtype=np.float64) - np.asarray(target)
    dirs = dirs[np.linalg.norm(dirs, axis=1) > 1e-9]
    if len(dirs) == 0:
        return 0
    lon = np.arctan2(dirs[:, 2], dirs[:, 0])                      # [-pi, pi]
    lat = np.arcsin(np.clip(dirs[:, 1] / np.linalg.norm(dirs, axis=1), -1, 1))  # [-pi/2, pi/2]
    ilon = np.floor((lon + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    ilat = np.clip(np.floor((lat + np.pi / 2) / np.pi * (bins // 2)).astype(int), 0, bins // 2 - 1)
    return len(set(zip(ilon.tolist(), ilat.tolist())))


def iou(a, b) -> float:
    """IoU of two [x1,y1,x2,y2] boxes (any consistent units)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    area = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / area if area > 0 else 0.0
