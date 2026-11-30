"""Download the Brush universal CLI (used automatically when the gsplat wheel can't run
on your GPU — e.g. RTX 50-series). Windows: prebuilt zip. macOS/Linux: needs `cargo
install brush-app` or the repo's cargo build (see recon3d/README.md).
Run: python -m recon3d.tools.get_brush"""
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

BRUSH_DIR = Path(__file__).resolve().parents[1] / "bin" / "brush"
API = "https://api.github.com/repos/ArthurBrussee/brush/releases/latest"


def main() -> int:
    if sys.platform != "win32":
        print("Prebuilt Brush binaries ship as .zip only for Windows. On macOS/Linux the\n"
              "gsplat wheel works out of the box; otherwise build Brush: git clone\n"
              "https://github.com/ArthurBrussee/brush && cargo run --release (needs Rust).")
        return 1
    req = urllib.request.Request(API, headers={"User-Agent": "recon3d"})
    rel = json.load(urllib.request.urlopen(req, timeout=30))
    asset = next(a for a in rel["assets"] if a["name"].endswith("x86_64-pc-windows-msvc.zip"))
    dest = BRUSH_DIR / "brush_app.exe"
    if dest.exists():
        print("already installed:", dest)
        return 0
    BRUSH_DIR.mkdir(parents=True, exist_ok=True)
    zp = BRUSH_DIR / "brush.zip"
    print(f"downloading {asset['name']} ({asset['size'] // 1024 // 1024} MB)...")
    with urllib.request.urlopen(asset["browser_download_url"], timeout=900) as r, \
            open(zp, "wb") as f:
        shutil.copyfileobj(r, f)
    with zipfile.ZipFile(zp) as z:
        for n in z.namelist():
            if n.lower().endswith(".exe"):
                with z.open(n) as src, open(dest, "wb") as out:
                    shutil.copyfileobj(src, out)
                break
    zp.unlink()
    print("installed:", dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
