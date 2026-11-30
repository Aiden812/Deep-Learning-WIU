"""V2 stage: learned per-frame depth + surface normals (Spirula `geometry`, MoGe-2).

Runs BEFORE train: spirula train auto-reads <dataset>/depths + <dataset>/normals
(--load-depths/--load-normals default 1), which is what turns the reconstruction
from "look-alike fog" into a depth-supervised surface. Soft stage: if the binary
or its cached models are missing the orchestrator skips the stage and the classic
pipeline continues unchanged.

python -m recon3d.stage_geometry --job data/recon/<id>
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from . import config
from .stage_train import _prepare_brush_data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, type=Path)
    a = ap.parse_args()
    data = _prepare_brush_data(a.job)  # same COLMAP layout train will use
    if any((data / "depths").glob("*")):
        print("geometry: depths already present, nothing to do")
        return 0
    if not config.SPIRULA_EXE.exists():
        print("ERROR: geometry: spirula binary missing", file=sys.stderr)
        return 1
    cmd = [str(config.SPIRULA_EXE), "geometry", str(data),
           "--depth", "--max-size", "1024"]
    print("geometry:", " ".join(cmd))
    rc = subprocess.run(cmd, cwd=str(config.REPO), stdin=subprocess.DEVNULL,
                        env=config.spirula_env()).returncode
    n = len(list((data / "depths").glob("*"))) if (data / "depths").exists() else 0
    if rc != 0 or n == 0:
        print(f"ERROR: geometry failed rc={rc} depths_written={n} "
              "(model cache? recon3d/.appdata/Local/spirula-studio/models — "
              "see recon3d/README.md)", file=sys.stderr)
        return 1
    print(f"geometry: {n} depth maps (+normals) written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
