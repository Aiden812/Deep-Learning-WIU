"""Build a synthetic ARKit recording zip (same fixture as tests/test_recon_unit.py):
python -m recon3d.tools.make_arkit_fixture out.zip [n_frames]"""
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .test_recon_like import c2w_arc, write_png16


def main(out="arkit_fixture.zip", n=8):
    with tempfile.TemporaryDirectory() as td:
        arkit = Path(td) / "arkit"
        arkit.mkdir()
        rows = []
        for i in range(n):
            h, w = 96, 128
            img = np.full((h, w, 3), 120, np.uint8)
            cv2.circle(img, (64 + int(20 * np.cos(i)), 48), 18, (30, 30, 200), -1)
            cv2.imwrite(str(arkit / f"f{i:04d}.jpg"), img)
            write_png16(arkit / f"f{i:04d}.png", np.full((48, 64), 60, np.uint16))
            rows.append({"i": i, "secs": 0.2 * i, "color": f"f{i:04d}.jpg",
                         "depth": f"f{i:04d}.png", "pose": c2w_arc(i, n),
                         "tracking": "normal",
                         "intrinsics": {"fx": 100, "fy": 100, "cx": 64, "cy": 48,
                                        "width": w, "height": h},
                         "depth_intrinsics": {"fx": 50, "fy": 50, "cx": 32, "cy": 24,
                                              "width": 64, "height": 48}})
        (arkit / "manifest.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows), "utf-8")
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(arkit.iterdir()):
                zf.write(f, f"arkit/{f.name}")
    print("wrote", out)


if __name__ == "__main__":
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    main(sys.argv[1] if len(sys.argv) > 1 else "arkit_fixture.zip", n)
