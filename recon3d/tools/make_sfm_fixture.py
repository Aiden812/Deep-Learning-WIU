"""Synthetic SfM test video: two textured planes at different depths, camera translates
and yaws -> real parallax, dense SIFT-able features. If pycolmap can't register THIS,
the pipeline (not the footage) is broken. Usage: python -m recon3d.tools.make_sfm_fixture out.mp4"""
import sys

import cv2
import numpy as np

W, H, N = 800, 600, 30
FX = FY = 700.0
CX, CY = W / 2, H / 2


def blob_plane(depth, rng, step=28.0):
    """coloured discs on a fronto-parallel plane at z=depth (world units)."""
    pts, cols = [], []
    for x in np.arange(-0.4, 0.4, step / FX * depth):
        for y in np.arange(-0.28, 0.28, step / FY * depth):
            pts.append((x + rng.uniform(-0.004, 0.004), y + rng.uniform(-0.004, 0.004), depth))
            cols.append(tuple(int(c) for c in rng.integers(40, 255, 3)))
    return np.array(pts), cols


def main(out="sfm_fixture.mp4"):
    rng = np.random.default_rng(1)
    far_p, far_c = blob_plane(2.0, rng)
    near_p, near_c = blob_plane(1.5, rng)
    w = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 8, (W, H))
    for i in range(N):
        ph = 2 * np.pi * i / N
        tx, yaw = 0.06 * np.sin(ph), 0.06 * np.sin(ph + 1.0)
        img = np.full((H, W, 3), 30, np.uint8)
        for pass_ in ((far_p, far_c, tx * 0.75), (near_p, near_c, tx)):  # far drawn first
            p3, cols, dx = pass_
            c = p3 - np.array([dx, 0.0, 0.0])
            cy, sy = np.cos(yaw), np.sin(yaw)
            x = c[:, 0] * cy + c[:, 2] * sy
            z = -c[:, 0] * sy + c[:, 2] * cy
            u = (FX * x / z + CX).astype(np.int32)
            v = (FY * c[:, 1] / z + CY).astype(np.int32)
            r = np.clip((FX * 0.012 / z).astype(np.int32), 3, 14)
            for ui, vi, ri, ci in zip(u, v, r, cols):
                if 0 <= ui < W and 0 <= vi < H:
                    cv2.circle(img, (ui, vi), ri, ci, -1)
        w.write(img)
    w.release()
    print("wrote", out, N, "frames")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sfm_fixture.mp4")
