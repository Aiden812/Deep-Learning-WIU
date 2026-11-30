"""Keep the main scan cluster + anything near it; drop floating junk.

TSDF meshes from phone scans carry drifting background chunks (walls, floor)
and tiny floater islands. Components are chained transitively: the largest
shell seeds the kept set, then any component within `--tol-frac` of the main
bbox diagonal from ALREADY-KEPT geometry joins it (so ears/hair patches that
only touch the head through a neighbour still survive). A component survives
if it is big (>= --min-faces, default 100) or large relative to the main
shell (>= --min-share of its faces); hair-thin specks stay out even when
close. GLB output keeps the baked texture/UVs; PLY is geometry-only for
raycasting/filtering.

Usage: python -m recon3d.tools.clean_mesh_components --mesh <glb|ply>
          [--output-glb f] [--output-ply f] [--tol-frac 0.03]
          [--min-faces 100] [--min-share 0.0005] [--report]
"""
from __future__ import annotations

import argparse
from collections import deque

import numpy as np
import trimesh


def _components(face_adjacency, n_faces):
    """Connected components over faces (face_adjacency = pairs of adjacent faces)."""
    parent = np.arange(n_faces)

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:  # path compression (iterative: no recursion limits)
            parent[x], x = root, parent[x]
        return root

    for a, b in face_adjacency:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    groups = {}
    for f in range(n_faces):
        groups.setdefault(find(f), []).append(f)
    return [np.asarray(g) for g in groups.values()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True, help="input glb or ply")
    ap.add_argument("--output-glb", default=None)
    ap.add_argument("--output-ply", default=None)
    ap.add_argument("--tol-frac", type=float, default=0.03,
                    help="join components within tol_frac * main bbox diagonal (default 0.03)")
    ap.add_argument("--min-faces", type=int, default=100,
                    help="a component this big survives proximity+size checks")
    ap.add_argument("--min-share", type=float, default=0.0005,
                    help="or a component with >= this share of the main shell's faces")
    ap.add_argument("--no-chain", action="store_true",
                    help="measure distance only against the main shell")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    if not (args.output_glb or args.output_ply):
        ap.error("give --output-glb and/or --output-ply")

    m = trimesh.load(args.mesh, force="mesh", process=False)
    comps = _components(m.face_adjacency, len(m.faces))
    comps.sort(key=len, reverse=True)
    main = comps[0]

    from scipy.spatial import cKDTree
    comp_key = [np.unique(m.faces[g]) for g in comps]
    comp_pts = [m.vertices[k] for k in comp_key]
    main_diag = float(np.linalg.norm(comp_pts[0].max(0) - comp_pts[0].min(0)))
    tol = args.tol_frac * main_diag

    # component-graph edges: candidate pairs = AABBs (expanded by tol) overlap;
    # centroid/sphere tests miss big sprawling components whose CENTROIDS are far.
    n = len(comps)
    bmin = np.stack([p.min(0) for p in comp_pts])
    bmax = np.stack([p.max(0) for p in comp_pts])
    adj: list[list] = [[] for _ in range(n)]
    CH = 512
    for s in range(0, n, CH):
        e = min(s + CH, n)
        lo, hi = bmin[s:e], bmax[s:e]  # (c,3)
        ov = (((bmin[None, :, 0] - tol <= hi[:, 0:1]) & (bmax[None, :, 0] + tol >= lo[:, 0:1]) &
               (bmin[None, :, 1] - tol <= hi[:, 1:2]) & (bmax[None, :, 1] + tol >= lo[:, 1:2]) &
               (bmin[None, :, 2] - tol <= hi[:, 2:3]) & (bmax[None, :, 2] + tol >= lo[:, 2:3])))
        for a, js in zip(range(s, e), ov):
            for j in np.nonzero(js)[0]:
                j = int(j)
                if j <= a:
                    continue
                pa, pb = (comp_pts[a], comp_pts[j]) if len(comp_pts[a]) <= len(comp_pts[j]) else (comp_pts[j], comp_pts[a])
                d = float(cKDTree(pb).query(pa)[0].min())
                adj[a].append((j, d))
                adj[j].append((a, d))

    def dist(i, j):
        return min((d for (k, d) in adj[i] if k == j), default=0.0 if i == j else np.inf)

    # BFS chaining from the main component through near neighbours
    kept = {0}
    queue = deque([0])
    while queue:
        i = queue.popleft()
        for j, d in adj[i]:
            if j in kept or d > tol:
                continue
            big_enough = len(comps[j]) >= args.min_faces or \
                len(comps[j]) >= args.min_share * len(main)
            if big_enough:
                kept.add(j)
                queue.append(j)
    kept_comps = sorted(kept)
    dropped_f = sum(len(g) for k, g in enumerate(comps) if k not in kept)

    faces = np.sort(np.concatenate([comps[k] for k in kept_comps]))
    out = m.submesh([faces], append=True)
    print(f"components={n} kept={len(kept_comps)} dropped_faces={dropped_f} "
          f"tol={tol:.4f} (diag {main_diag:.2f}) kept_faces={len(faces)}/{len(m.faces)}")
    if args.report:
        for i in kept_comps[1:13]:
            print(f"  kept comp faces={len(comps[i])} minDistToMain={dist(0, i):.3f}")
        far = [(k, comps[k]) for k in range(n) if k not in kept]
        far.sort(key=lambda t: -len(t[1]))
        for k, g in far[:8]:
            print(f"  dropped faces={len(g)} minDistToMain={dist(0, k):.3f}")

    if args.output_glb:
        blob = out.export(file_type="glb")
        with open(args.output_glb, "wb") as fh:
            fh.write(blob)
    if args.output_ply:
        out.export(args.output_ply)


if __name__ == "__main__":
    main()
