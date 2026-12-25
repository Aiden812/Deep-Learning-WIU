"""Headless recon run: python -m recon3d.tools.run_job <video.mp4> [--arkit rec.zip]
Creates a job, runs every stage synchronously in this process tree (same subprocess
protocol as the server), and prints where the outputs land."""
import argparse
import sys
import time
from pathlib import Path

from .. import jobstore, orchestrator
from ..service import _safe_extract


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?", help="video file (omit for an ARKit-only job)")
    ap.add_argument("--arkit", help="ARKit recording zip (arkit/manifest.jsonl inside)")
    ap.add_argument("--mode", choices=("preview", "fast", "detailed"), default="preview",
                    help="measured point cloud (default) or fitted model with screening overlays")
    a = ap.parse_args(argv)
    if not a.video and not a.arkit:
        ap.error("give a video, --arkit <zip>, or both")

    jd = jobstore.new_job()
    if a.arkit:
        _safe_extract(Path(a.arkit), jd)
        if not (jd / "arkit" / "manifest.jsonl").exists():
            sys.exit("zip has no arkit/manifest.jsonl")
    if a.video:
        src = Path(a.video)
        if not src.exists():
            sys.exit(f"no such file: {src}")
        (jd / "video.mp4").write_bytes(src.read_bytes())
    vbytes = (jd / "video.mp4").stat().st_size if (jd / "video.mp4").exists() else 0
    jobstore.write_meta(jd, mode="detailed" if a.mode == "fast" else a.mode, fast=a.mode == "fast", has_arkit=a.arkit is not None, video_bytes=vbytes)

    t0 = time.time()
    orchestrator.run_job(jd)
    st = jobstore.status(jd)
    ok = st.get("status") == "done"
    print(f"{'done' if ok else 'FAILED'} in {time.time() - t0:.0f}s")
    print("outputs:", jd / "out")
    if not ok:
        print("reason:", st.get("fallback_reason"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
