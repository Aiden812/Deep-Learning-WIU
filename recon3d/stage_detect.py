"""stage_detect — run the existing YOLO detector on the selected frames.

Runs in the SERVER interpreter (orchestrator marks it "server"): it loads the same demo
module prototype/Daniel/server.py uses (models/classifier/demo/Daniel/Codex/app.py) so the
3D path can never drift from the 2D screening — same weights, same operating point.

The mouth gate is skipped on purpose: every recon frame comes from a video the 2D screening
already accepted as intraoral.

Output <job>/detect_boxes.json:
  {"conf": <detector operating point>, "frames":
      [{"file", "i", "boxes": [{"class","display_name","conf","confident","box":[x1..y2 fractions]}]}]}
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from . import jobstore

REPO = Path(__file__).resolve().parents[1]
DEMO_DIR = REPO / "models" / "classifier" / "demo" / "Daniel" / "Codex"


def load_demo():
    sys.path.insert(0, str(DEMO_DIR))
    spec = importlib.util.spec_from_file_location("daniel_demo", DEMO_DIR / "app.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    return demo


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, type=Path)
    args = ap.parse_args()
    job = args.job
    from PIL import Image  # server interpreter has PIL/torch

    demo = load_demo()
    if demo.DETECTOR is None:
        print(f"ERROR: detect: detector not loaded ({demo.DETECTOR_ERROR or 'DEMO_DETECTOR=0'})",
              file=sys.stderr)
        return 1

    man = json.loads((job / "frames_manifest.json").read_text(encoding="utf-8"))
    out = {"conf": demo.DETECTOR.conf, "frames": []}
    n = len(man["frames"])
    for k, fr in enumerate(man["frames"]):
        im = Image.open(job / "frames" / fr["file"]).convert("RGB")
        boxes = demo.DETECTOR(im)
        # Detector image payload (data URL) is not needed here.
        for b in boxes:
            b.pop("image", None)
        out["frames"].append({"file": fr["file"], "i": fr["i"], "boxes": boxes})
        if k % 10 == 0 or k == n - 1:
            jobstore.write_progress(job, "detect", k + 1, n, "running YOLO")
    (job / "detect_boxes.json").write_text(json.dumps(out), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
