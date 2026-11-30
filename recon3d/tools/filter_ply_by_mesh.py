"""Drop splats that float away from the reconstructed surface.

The surface mesh (spirula mesh --method tsdf) is the geometry truth; a Gaussian
whose centre sits further from that surface than its own footprint (plus a
small margin) is a floater regardless of its opacity -- opacity pruning alone
keeps confident floaters. Uses a KD-tree over mesh surface samples.

  python -m recon3d.tools.filter_ply_by_mesh --ply out/model.ply \
      --mesh out/mesh.ply --out out/model_surf.ply [--tol-scale 3] [--tol-min-frac 0.004]

mesh may be a spirula mesh PLY (vertices + faces) or a plain point cloud PLY
(--as-points skips triangle sampling). Standard 3DGS columns are preserved.
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np


def read_ply(path: Path):
    """Return (dtype array of vertex props, faces or None)."""
    raw = path.read_bytes()
    eoh = raw.find(b"end_header") + len(b"end_header") + 1
    header = raw[:eoh].decode("ascii", "replace")
    props, n, nface, fmt = [], 0, 0, "ascii"
    for ln in header.splitlines():
        t = ln.split()
        if not t:
            continue
        if t[0] == "format":
            fmt = t[1]
        elif t[0] == "element" and t[1] == "vertex":
            n = int(t[2])
        elif t[0] == "element" and t[1] == "face":
            nface = int(t[2])
        elif t[0] == "property" and t[1] != "list":
            props.append((t[2], {"char": "i1", "uchar": "u1", "short": "i2",
                                 "ushort": "u2", "float": "f4", "double": "f8",
                                 "int": "i4", "uint": "u4"}[t[1]]))
    if fmt != "binary_little_endian":
        raise SystemExit(f"ERROR: only binary_little_endian supported, got {fmt}")
    dt = np.dtype([(nm, "<" + tk) for nm, tk in props])
    off = eoh
    v = np.frombuffer(raw, dtype=dt, offset=off, count=n)
    off += n * dt.itemsize
    faces = None
    if nface:
        faces = []
        pos = off
        for _ in range(nface):
            k = raw[pos]
            pos += 1
            idx = struct.unpack_from(f"<{k}i", raw, pos)
            pos += 4 * k
            if k >= 3:
                faces.append((idx[0], idx[1], idx[2]))
        faces = np.asarray(faces, dtype=np.int32)
    return v, faces


def surface_samples(verts: np.ndarray, faces: np.ndarray, budget: int):
    """Point samples on triangles, density ~ uniform by area."""
    tri = verts[faces]  # (F,3,3)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if areas.size == 0 or areas.sum() <= 0:
        return verts.copy()
    per = np.maximum(1, (areas / areas.sum() * budget).astype(np.int64))
    # cap any single face's share so degenerate slivers don't starve the rest
    per = np.minimum(per, max(8, budget // max(1, faces.shape[0] // 4)))
    rng = np.random.default_rng(0)
    out = []
    for f_idx in np.flatnonzero(per > 0):
        k = int(per[f_idx])
        r1 = rng.random(k)
        r2 = rng.random(k)
        s = np.sqrt(r1)
        w0 = 1 - s
        w1 = s * (1 - r2)
        w2 = s * r2
        p = (tri[f_idx, 0] * w0[:, None] + tri[f_idx, 1] * w1[:, None]
             + tri[f_idx, 2] * w2[:, None])
        out.append(p)
    return np.concatenate(out, 0) if out else verts.copy()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol-scale", type=float, default=3.0,
                    help="multiple of the splat's mean radius allowed off-surface")
    ap.add_argument("--tol-min-frac", type=float, default=0.004,
                    help="minimum tolerance as a fraction of mesh bbox diagonal")
    ap.add_argument("--samples", type=int, default=1_500_000)
    ap.add_argument("--as-points", action="store_true")
    a = ap.parse_args(argv)

    spl, faces = read_ply(Path(a.mesh))
    verts = np.stack([spl["x"], spl["y"], spl["z"]], 1)
    if not a.as_points and faces is not None and len(faces):
        pts = surface_samples(verts, faces, a.samples)
    else:
        pts = verts
    diag = float(np.linalg.norm(verts.max(0) - verts.min(0)))
    tol_min = a.tol_min_frac * diag
    print(f"mesh: {len(verts)} verts {0 if faces is None else len(faces)} faces "
          f"-> {len(pts)} samples, bbox diag {diag:.3f}, tol_min {tol_min:.4f}")

    from scipy.spatial import cKDTree
    tree = cKDTree(pts)

    splat, _ = read_ply(Path(a.ply))
    cen = np.stack([splat["x"], splat["y"], splat["z"]], 1)
    finite = np.isfinite(cen).all(1)
    rad = (np.exp(np.clip((splat["scale_0"] + splat["scale_1"] + splat["scale_2"]) / 3,
                          -30, 10)) if "scale_0" in splat.dtype.names
           else np.full(len(splat), tol_min / 3))
    d, _ = tree.query(cen, k=1, workers=-1)
    keep = finite & (d <= a.tol_scale * rad + tol_min)
    print(f"splats: {len(splat)} -> kept {int(keep.sum())} "
          f"(dropped {int((~keep).sum())}); "
          f"median dist {np.median(d[finite]):.4f} p95 {np.percentile(d[finite], 95):.4f}")
    if keep.sum() < 0.05 * len(splat):
        print("ERROR: filter kept <5% of splats — mesh/metric mismatch? not writing",
              file=sys.stderr)
        return 2
    rec = splat[keep]

    # rewrite ply with the same header shape but the new count
    src = Path(a.ply).read_bytes()
    eoh = src.find(b"end_header") + len(b"end_header") + 1
    head = src[:eoh].decode("ascii").splitlines()
    for i, ln in enumerate(head):
        if ln.startswith("element vertex"):
            head[i] = f"element vertex {len(rec)}"
    hdr = "\n".join(head) + "\n"
    Path(a.out).write_bytes(hdr.encode("ascii") + rec.tobytes())
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
