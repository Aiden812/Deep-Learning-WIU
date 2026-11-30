"""Download the Spirula Studio prebuilt binary into recon3d/bin/spirula/.

Spirula (github.com/harry7557558/spirula-studio) is a local, free, single-binary
Vulkan trainer/SfM suite — our preferred trainer on GPUs where the gsplat CUDA
wheel has no build (e.g. RTX 50-series). Standard-library only; run with any python.
"""
import io
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEST = Path(os.environ.get("RECON_SPIRULA",
                           str(REPO / "recon3d" / "bin" / "spirula" / "spirula.exe")))
API = "https://api.github.com/repos/harry7557558/spirula-studio/releases/latest"


def main() -> int:
    if DEST.exists():
        print(f"already present: {DEST}")
        return 0
    if not sys.platform.startswith("win"):
        print("spirula binaries for linux/macos exist too; download the matching "
              "archive from the releases page and point RECON_SPIRULA at the binary.")
        print(API)
        return 1
    req = urllib.request.Request(API, headers={"User-Agent": "recon3d"})
    rel = json.load(urllib.request.urlopen(req, timeout=30))
    asset = next(a for a in rel["assets"] if "windows" in a["name"])
    print(f"downloading {asset['name']} ({asset['size'] // 2**20} MB) ...")
    data = urllib.request.urlopen(asset["browser_download_url"], timeout=600).read()
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".exe")]
        z.extract(names[0], DEST.parent)
        os.replace(DEST.parent / names[0], DEST)
    print(f"installed: {DEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
