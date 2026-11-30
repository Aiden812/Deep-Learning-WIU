"""Crop a mesh to the surface actually covered by a point/splat cloud.

TSDF meshing fuses per-camera DEPTH maps, which describe the whole scene even
when the splat model was trained mouth-only. This drops every face whose
centroid is farther than --tol-frac (of the point-cloud bbox diagonal) from
any confident splat, leaving only the region the model really reconstructed.

Usage:
    python -m recon3d.tools.crop_mesh_by_points --mesh out/mesh_textured.glb \
        --ply out/model.ply --out-glb out/mesh.glb --out-ply-source \
        --ply-mesh out/mesh_vertexcolor.ply --out-ply out/mesh.ply
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mesh", required=True, help="source mesh (.glb/.ply)")
    ap.add_argument("--ply", required=True, help="splat/point cloud .ply to crop toward")
    ap.add_argument("--out-glb", help="write cropped mesh here (glb)")
    ap.add_argument("--out-ply", help="write cropped mesh here (ply)")
    ap.add_argument("--ply-mesh", help="use this ply-variant of the mesh for --out-ply "
                        "(keeps vertex colors; default: --mesh)")
    ap.add_argument("--tol-frac", type=float, default=0.015,
                    help="keep faces within tol_frac * point bbox diag (default 1.5%%)")
    ap.add_argument("--min-alpha", type=float, default=0.1,
                    help="ignore splats with sigmoid(opacity) below this")
    a = ap.parse_args(argv)

    import trimesh
    from scipy.spatial import cKDTree
    from .filter_ply_by_mesh import read_ply

    v, _ = read_ply(Path(a.ply))
    op = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float32)))
    pts = np.stack([v["x"], v["y"], v["z"]], 1)[op >= a.min_alpha]
    if len(pts) < 50:  # too sparse to trust the alpha cut; fall back to all
        pts = np.stack([v["x"], v["y"], v["z"]], 1)
    diag = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    tol = a.tol_frac * diag
    tree = cKDTree(pts)

    def crop(path):
        m = trimesh.load(str(path), force="mesh")
        cent = m.triangles_center
        d, _ = tree.query(cent)
        keep = d <= tol
        out = m.submesh([np.nonzero(keep)[0]], append=True)
        print(f"crop {Path(path).name}: faces {int(keep.sum())}/{len(cent)} kept "
              f"(verts {len(out.vertices)}, tol {tol:.3f}, cloud {len(pts)} pts)")
        return out

    if a.out_glb:
        m = crop(Path(a.mesh))
        Path(a.out_glb).write_bytes(m.export(file_type="glb"))
    if a.out_ply:
        m = crop(Path(a.ply_mesh or a.mesh))
        Path(a.out_ply).write_bytes(m.export(file_type="ply"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
