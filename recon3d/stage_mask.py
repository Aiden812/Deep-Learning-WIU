"""V2 stage: per-frame subject masks via Spirula's bundled BiRefNet (soft).

White = the subject (the patient's face), black = background/edges. Trained with
--mask-mode segment the black pixels are learned as EMPTY SPACE, so hands, walls
and hair-halos stop growing confident floaters. BiRefNet is MIT-licensed; the
acceptance is recorded in the redirected gui.conf (see config.spirula_env).

Weak on extreme close-ups (subject ≈ whole frame), which is fine: it costs
nothing then and the TSDF + surface filter carry the floater fight.

python -m recon3d.stage_mask --job data/recon/<id>
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from . import config
from .stage_train import _prepare_brush_data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, type=Path)
    a = ap.parse_args()
    data = _prepare_brush_data(a.job)
    masks = data / "masks"
    if any(masks.glob("*.png")):
        print("mask: masks already present, nothing to do")
        return 0
    if not config.SPIRULA_EXE.exists():
        print("ERROR: mask: spirula binary missing", file=sys.stderr)
        return 1
    imgs = sorted((data / "images").glob("*"))
    if not imgs:
        print("ERROR: mask: no images", file=sys.stderr)
        return 1
    masks.mkdir(exist_ok=True)
    env = config.spirula_env()
    written = 0
    with tempfile.TemporaryDirectory(prefix="recon_sam_") as td:
        for i, im in enumerate(imgs):
            od = Path(td) / im.stem
            rc = subprocess.run(
                [str(config.SPIRULA_EXE), "sam", "segment", "--model", "birefnet-lite",
                 "--image", str(im), "--out", str(od), "--accept-license", "birefnet=yes"],
                cwd=str(config.REPO), stdin=subprocess.DEVNULL, env=env).returncode
            if rc != 0:
                continue
            pngs = [p for p in od.glob("*.png") if "overlay" not in p.name.lower()]
            if pngs:
                (masks / f"{im.stem}.png").write_bytes(pngs[0].read_bytes())
                written += 1
            if i % 20 == 19:
                print(f"mask: {i + 1}/{len(imgs)} frames")
    if written == 0:
        print("ERROR: mask: BiRefNet wrote no masks (weights cached? "
              "recon3d/.appdata)", file=sys.stderr)
        return 1
    print(f"mask: {written}/{len(imgs)} subject masks written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
