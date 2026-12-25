"""Download what the surface pipeline needs: Depth Anything 3 (code + weights) and the
MediaPipe person segmenter. Standard library only; needs git on the PATH.

    python recon3d/tools/get_da3.py            # DA3-GIANT-1.1, 5.4 GB, best shape
    RECON_DA3_MODEL=DA3-BASE python recon3d/tools/get_da3.py

Licences: the code is Apache-2.0. The GIANT and LARGE weights are CC BY-NC 4.0 (research and
coursework, not a commercial product); DA3-BASE is Apache-2.0.
"""
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon3d import config  # noqa: E402

REPO = "https://github.com/ByteDance-Seed/Depth-Anything-3"
COMMIT = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
SEGMENTER = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/"
             "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite")


def fetch(url: str, dest: Path) -> None:
    if dest.is_file():
        print(f"already present: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
        total, got, shown = int(r.headers.get("Content-Length") or 0), 0, -1
        while chunk := r.read(1 << 22):
            f.write(chunk)
            got += len(chunk)
            if total and got * 20 // total != shown:
                shown = got * 20 // total
                print(f"  {got / 2**20:.0f} of {total / 2**20:.0f} MB", flush=True)
    if total and got != total:
        raise OSError(f"{url}: got {got} of {total} bytes, run this again")
    part.replace(dest)


def main() -> int:
    root = config.DA3_SRC.parent
    if not config.DA3_SRC.is_dir():
        root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", REPO, str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "checkout", "--quiet", COMMIT], check=True)
    base = f"https://huggingface.co/depth-anything/{config.DA3_MODEL}/resolve/main/"
    fetch(base + "model.safetensors", config.DA3_WEIGHTS / "model.safetensors")
    fetch(SEGMENTER, config.SEGMENTER)
    print("ready" if config.surface_ready() else "RECON_SURFACE is off")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
