"""stage_extract — video (or ARKit bundle) -> frames/ + frames_manifest.json.

Video path: evenly sampled candidates (~2.5x MAX_VIEWS so blur filtering has room), each
scored by Laplacian variance on a small grey crop; blurry frames (below half the median) are
dropped, the rest are thinned evenly to MAX_VIEWS and stored as JPEG with long side
FRAME_SIDE. File names are renumbered to capture order (frame_0000.jpg...).

ARKit path (LiDAR bundle already unpacked by the service into <job>/arkit/): keep frames with
tracking == "normal", renumber in order, resize color to FRAME_SIDE and rescale the stored
intrinsics by the same factor, keep 16-bit mm depth PNGs at their own size/intrinsics.

Manifest (consumed by every later stage):
  {"backend": "video"|"arkit", "width", "height", "fps",
   "frames": [{"i", "secs", "file", "blur"?, and for arkit: fx,fy,cx,cy (color res, scaled),
               pose (16, row-major ARKit c2w), depth_file, depth_w/h/fx/fy/cx/cy}]}
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from . import colmap_io, config, jobstore
from .geometry import arkit_c2w_to_colmap


def _blur(bgr: np.ndarray) -> float:
    g = cv2.cvtColor(cv2.resize(bgr, None, fx=0.25, fy=0.25,
                                interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def _thin(idxs: list[int], limit: int) -> list[int]:
    if len(idxs) <= limit:
        return idxs
    keep = np.linspace(0, len(idxs) - 1, limit).round().astype(int)
    return [idxs[k] for k in np.unique(keep)]


def extract_video(job: Path, cap: cv2.VideoCapture) -> dict | None:
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    # Candidate indices: ~2.5x what we need, but never denser than every 3rd frame (video of a
    # mouth moves slowly; adjacent frames are near-duplicates).
    want = min(config.MAX_VIEWS, max(12, n_total // 3 if n_total > 0 else config.MAX_VIEWS))
    n_cand = min(max(want * 2 + 1, want), n_total if n_total > 0 else want * 3)
    stride = max(3, (n_total or n_cand * 3) // max(n_cand, 1))
    cands = list(range(0, n_total or stride * n_cand, stride))[: max(n_cand, want)]

    scores: dict[int, float] = {}
    tmp = job / "frames_raw"
    tmp.mkdir(parents=True, exist_ok=True)
    i = 0
    ci = 0
    while ci < len(cands):
        if i < cands[ci]:
            if not cap.grab():
                break
            i += 1
            continue
        ok, bgr = cap.read()
        if not ok:
            break
        scores[i] = _blur(bgr)
        cv2.imwrite(str(tmp / f"{i:05d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        i += 1
        ci += 1
        if ci % 20 == 0:
            jobstore.write_progress(job, "extract", ci, len(cands), "scoring frames")
    if not scores:
        print("ERROR: extract: no readable frames in the video", file=sys.stderr)
        return None

    med = float(np.median(list(scores.values())))
    sharp = [i for i in sorted(scores) if scores[i] >= max(med * 0.5, 15.0)]
    if len(sharp) < 6:  # everything is "blurry" (low texture mouth): keep best half by score
        sharp = sorted(scores, key=lambda k: -scores[k])[: max(6, len(scores) // 2)]
    chosen = _thin(sharp, config.MAX_VIEWS)

    frames = []
    (job / "frames").mkdir(parents=True, exist_ok=True)
    for k, src_i in enumerate(chosen):
        src = tmp / f"{src_i:05d}.jpg"
        im = cv2.imread(str(src))
        h, w = im.shape[:2]
        s = config.FRAME_SIDE / max(h, w)
        if s < 1.0:
            im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        dst = f"frame_{k:04d}.jpg"
        cv2.imwrite(str(job / "frames" / dst), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        frames.append({"i": src_i, "secs": round(src_i / fps, 2), "file": dst,
                       "blur": round(scores[src_i], 1)})
    shutil.rmtree(tmp, ignore_errors=True)
    h, w = (cv2.imread(str(job / "frames" / frames[0]["file"])).shape[:2])
    return {"backend": "video", "width": w, "height": h, "fps": fps, "frames": frames}


def extract_arkit(job: Path) -> dict | None:
    entries = colmap_io.read_arkit_manifest(job)
    good = [e for e in entries if e.get("tracking") == "normal"
            and (job / "arkit" / e["color"]).exists()]
    if len(good) < 6:
        print(f"ERROR: extract: ARKit bundle usable only for {len(good)} frames "
              f"(tracking lost) — need 6", file=sys.stderr)
        return None
    if len(good) > config.MAX_VIEWS:
        good = [good[k] for k in np.linspace(0, len(good) - 1, config.MAX_VIEWS)
                .round().astype(int)]
    frames = []
    (job / "frames").mkdir(parents=True, exist_ok=True)
    for k, e in enumerate(good):
        src = job / "arkit" / e["color"]
        im = cv2.imread(str(src))
        if im is None:
            continue
        h, w = im.shape[:2]
        s = config.FRAME_SIDE / max(h, w)
        intr = e["intrinsics"]
        dst = f"frame_{k:04d}.jpg"
        if s != 1.0:  # intrinsics below are scaled by the same factor — keep them in lockstep
            im = cv2.resize(im, (round(w * s), round(h * s)),
                            interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        cv2.imwrite(str(job / "frames" / dst), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        dsrc = job / "arkit" / e["depth"]
        dfile = None
        dent = {}
        if dsrc.exists():
            dfile = f"depth_src/{dst.replace('.jpg', '.png')}"
            (job / "frames" / "depth_src").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dsrc, job / "frames" / dfile)
            di = e.get("depth_intrinsics") or {}
            dent = {"depth_file": dfile, "depth_w": int(di.get("width", 256)),
                    "depth_h": int(di.get("height", 192)), "depth_fx": di.get("fx", 128.0),
                    "depth_fy": di.get("fy", 128.0), "depth_cx": di.get("cx", 128.0),
                    "depth_cy": di.get("cy", 96.0)}
        frames.append({"i": int(e["i"]), "secs": e.get("secs"), "file": dst,
                       "fx": intr["fx"] * s, "fy": intr["fy"] * s,
                       "cx": intr["cx"] * s, "cy": intr["cy"] * s,
                       "pose": list(map(float, e["pose"])), **dent})
    if len(frames) < 6:
        print("ERROR: extract: unreadable ARKit color frames", file=sys.stderr)
        return None
    h, w = cv2.imread(str(job / "frames" / frames[0]["file"])).shape[:2]
    return {"backend": "arkit", "width": w, "height": h, "fps": None, "frames": frames}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, type=Path)
    return run(ap.parse_args().job)


def run(job: Path) -> int:
    if (job / "arkit" / "manifest.jsonl").exists():
        man = extract_arkit(job)
    else:
        cap = cv2.VideoCapture(str(job / "video.mp4"))
        try:
            man = extract_video(job, cap)
        finally:
            cap.release()
    if man is None:
        return 1
    jobstore._atomic(job / "frames_manifest.json", json.dumps(man, indent=1))   # the detector may be waiting for it
    n_arkit = sum(1 for f in man["frames"] if f.get("depth_file"))
    jobstore.write_progress(job, "extract", 1, 1,
                            f"{len(man['frames'])} frames ({man['backend']}"
                            + (f", {n_arkit} with LiDAR depth" if n_arkit else "") + ")")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
