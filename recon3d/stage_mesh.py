"""V2 stage: surface mesh + surface-proximity splat filter (soft).

Two jobs:
1. `spirula mesh --method tsdf` fuses per-camera depth from the trained run into
   a TSDF triangle mesh (floater components culled, unseen vertices culled) and
   exports out/mesh.ply (viewer mesh mode + lifting truth) and out/mesh.glb.
2. Our filter drops splats whose centre is further from that surface than their
   own footprint (3 x mean radius + 0.4% of the mesh diagonal). Confident
   floaters survive opacity pruning; proximity to the mesh does not lie.
   The filtered cloud replaces out/model.ply (original kept as model_presurf.ply).

python -m recon3d.stage_mesh --job data/recon/<id>
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import config, jobstore


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, type=Path)
    a = ap.parse_args()
    job, out = a.job, a.job / "out"
    run = out / "spirula" / "run"
    if not (run / "config.json").exists():
        # brush/gsplat trainer, or a trainer without a spirula run folder: nothing to mesh
        print("mesh: no spirula run folder — skipping")
        return 0
    data = out / "brush_data"
    mesh_base = out / "mesh"
    jobstore.write_progress(job, "mesh", 1, 4, "TSDF fusion from the trained splats")
    cmd = [str(config.SPIRULA_EXE), "mesh", str(run), "--data", str(data),
           "--output", str(mesh_base), "--method", "tsdf",
           "--format", "ply,glb+png", "--color", "vertex,texture",
           "--floater-min-faces", "300", "--cull-unseen", "1"]
    print("mesh:", " ".join(cmd))
    rc = subprocess.run(cmd, cwd=str(config.REPO), stdin=subprocess.DEVNULL,
                        env=config.spirula_env()).returncode
    # spirula names outputs <base>_vertexcolor.ply / <base>_vertexcolor.glb /
    # <base>_textured.glb — canonicalise to mesh.ply / mesh.glb for viewer+lift.
    for can, cands in {"mesh.ply": ["mesh_vertexcolor.ply", "mesh.ply"],
                       "mesh.glb": ["mesh_textured.glb", "mesh_vertexcolor.glb", "mesh.glb"]}.items():
        if (out / can).exists():
            continue
        for c in cands:
            if (out / c).exists():
                (out / can).write_bytes((out / c).read_bytes())
                break
    if rc != 0 or not (out / "mesh.ply").exists():
        print(f"ERROR: mesh extraction failed rc={rc}", file=sys.stderr)
        return 1

    # Component cleanup: TSDF meshes arrive shattered into thousands of floating
    # islands (drifting walls, fog). Keep the largest shell and everything that
    # CHAINS to it within tol-frac * its bbox diagonal (a shattered head is many
    # islands touching each other, so chaining must be transitive — and only
    # pieces with >= --min-faces join, so hair-thin specks stay out).
    jobstore.write_progress(job, "mesh", 2, 4, "dropping floating mesh islands")
    tol_frac = float(__import__("os").environ.get("RECON_MESH_TOL_FRAC", "0.05"))
    cc = [sys.executable, "-m", "recon3d.tools.clean_mesh_components",
          "--mesh", str(out / "mesh.glb"),
          "--output-glb", str(out / "mesh_clean.glb"),
          "--output-ply", str(out / "mesh_clean.ply"),
          "--tol-frac", str(tol_frac)]
    if subprocess.run(cc, cwd=str(config.REPO), stdin=subprocess.DEVNULL).returncode == 0 \
            and (out / "mesh_clean.ply").exists() and (out / "mesh_clean.glb").exists():
        (out / "mesh_full.ply").write_bytes((out / "mesh.ply").read_bytes())
        (out / "mesh_full.glb").write_bytes((out / "mesh.glb").read_bytes())
        (out / "mesh.ply").write_bytes((out / "mesh_clean.ply").read_bytes())
        (out / "mesh.glb").write_bytes((out / "mesh_clean.glb").read_bytes())
        print("mesh: component cleanup applied (full kept as mesh_full.*)")
    else:
        print("mesh: component cleanup skipped (kept full mesh)")

    # Mouth crop: the splats were trained on mouth masks, so the confident splat
    # cloud is a mouth-sized island. Keep only mesh faces near it — otherwise the
    # mesh mode shows the whole head/wall the depth maps also saw.
    if config.MOUTH_MASKS and (out / "model.ply").exists():
        jobstore.write_progress(job, "mesh", 3, 4, "cropping the mesh to the mouth")
        crop = [sys.executable, "-m", "recon3d.tools.crop_mesh_by_points",
                "--mesh", str(out / "mesh.glb"), "--ply", str(out / "model.ply"),
                "--out-glb", str(out / "mesh_crop.glb"),
                "--ply-mesh", str(out / "mesh.ply"),
                "--out-ply", str(out / "mesh_crop.ply"),
                "--tol-frac", __import__("os").environ.get("RECON_MESH_CROP_TOL", "0.03")]
        if subprocess.run(crop, cwd=str(config.REPO), stdin=subprocess.DEVNULL).returncode == 0 \
                and (out / "mesh_crop.glb").exists() and (out / "mesh_crop.ply").exists():
            (out / "mesh.glb").write_bytes((out / "mesh_crop.glb").read_bytes())
            (out / "mesh.ply").write_bytes((out / "mesh_crop.ply").read_bytes())
            print("mesh: cropped to mouth splat cloud")
        else:
            print("mesh: crop skipped (kept cleaned mesh)")

    model = out / "model.ply"
    jobstore.write_progress(job, "mesh", 3, 4, "trimming splats to the surface")
    fm = [sys.executable, "-m", "recon3d.tools.filter_ply_by_mesh",
          "--ply", str(model), "--mesh", str(out / "mesh.ply"),
          "--out", str(out / "model_surf.ply"),
          "--tol-scale", str(config.SURF_TOL_SCALE),
          "--tol-min-frac", str(config.SURF_TOL_MIN_FRAC)]
    rc = subprocess.run(fm, cwd=str(config.REPO), stdin=subprocess.DEVNULL).returncode
    note = "mesh ok"
    if rc == 0 and (out / "model_surf.ply").exists():
        (out / "model_presurf.ply").write_bytes(model.read_bytes())
        model.write_bytes((out / "model_surf.ply").read_bytes())
        note = "splats surface-filtered"
        # refresh bbox + count in metrics so the viewer frames the surviving cloud
        try:
            from .stage_train import _brush_ply_to_3dgs  # noqa: F401 (same ply reader)
            from .tools.filter_ply_by_mesh import read_ply
            rec, _ = read_ply(model)
            xyz = np.stack([rec["x"], rec["y"], rec["z"]], 1)
            mn, mx = xyz.min(0), xyz.max(0)
            mp = out / "metrics.json"
            pm = json.loads(mp.read_text(encoding="utf-8-sig"))
            pm.update({"n_gaussians": int(len(rec)),
                       "bbox_center": [float(x) for x in (mn + mx) / 2],
                       "bbox_radius": float(np.linalg.norm((mx - mn) / 2) or 0.1),
                       "model_note": "surface-filtered vs TSDF mesh"})
            mp.write_text(json.dumps(pm, indent=1), encoding="utf-8")
        except Exception as e:  # metrics are advisory, never fail the stage
            print(f"mesh: metrics refresh skipped: {e}")
    else:
        note = "splat filter skipped (mesh kept)"
    print("mesh:", note, "| out/mesh.ply + out/mesh.glb ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
