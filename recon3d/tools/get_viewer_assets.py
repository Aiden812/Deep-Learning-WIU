"""Vendor the two viewer dependencies into recon3d/viewer/vendor/ so the viewer works with
the LAN phone client fully offline (no CDN at demo time).

Downloads npm tarballs with stdlib only, pulls the ESM builds, then scans the splat module's
import specifiers and fetches anything else it needs (three addons etc.), recursively.

    python -m recon3d.tools.get_viewer_assets
"""
from __future__ import annotations

import io
import json
import re
import sys
import tarfile
import urllib.request
from pathlib import Path

VENDOR = Path(__file__).resolve().parents[1] / "viewer" / "vendor"
REG = "https://registry.npmjs.org"
SPEC_SPLATS = "@mkkellogg/gaussian-splats-3d"
MAX_DEPTH = 4


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "recon3d-viewer-assets"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def _pkg_version(name: str, want: str = "latest") -> str:
    meta = json.loads(_get(f"{REG}/{name.replace('/', '%2f')}"))
    if want == "latest":
        return meta["dist-tags"]["latest"]
    # satisfy a semver range the easy way: newest published version that satisfies prefix
    cands = sorted(meta["versions"], key=lambda v: [int(x) for x in re.findall(r"\d+", v)[:3]])
    digits = re.findall(r"\d+", want)
    for v in reversed(cands):
        if all(str(v).startswith(d) or str(v) == d for d in digits[:1]):
            return v
    return cands[-1]


def _extract_tar(files: bytes, wanted: dict[str, Path]) -> dict[str, bool]:
    """wanted: tar-internal-suffix -> dest path; returns which were found."""
    got = {k: False for k in wanted}
    with tarfile.open(fileobj=io.BytesIO(files), mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            for suffix, dest in wanted.items():
                if member.name.endswith(suffix):
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(tf.extractfile(member).read())
                    got[suffix] = True
    return got


def main() -> int:
    VENDOR.mkdir(parents=True, exist_ok=True)
    ver = _pkg_version(SPEC_SPLATS)
    print(f"{SPEC_SPLATS} latest = {ver}")
    tgz = _get(f"{REG}/{SPEC_SPLATS.replace('/', '%2f')}/-/{SPEC_SPLATS.split('/')[-1]}-{ver}.tgz")
    pkg = json.loads(_extract_and_read(tgz, "package/package.json"))
    entry = pkg.get("module") or pkg.get("main")
    print("ESM entry:", entry)
    _extract_tar(tgz, {entry: VENDOR / "splat.module.js"})

    three_want = (pkg.get("peerDependencies", {}) | pkg.get("dependencies", {})).get("three", "")
    three_ver = _pkg_version("three", three_want or "latest")
    print(f"three -> {three_ver}")
    tgz3 = _get(f"{REG}/three/-/three-{three_ver}.tgz")
    found = _extract_tar(tgz3, {"package/build/three.module.js": VENDOR / "three.module.js",
                                "package/build/three.core.js": VENDOR / "three.core.js"})
    if not found["package/build/three.module.js"]:
        print("ERROR: no build/three.module.js in three tarball", file=sys.stderr)
        return 1

    # resolve bare imports inside the splat module (recursively for addons files)
    pending = [("three", VENDOR / "splat.module.js")]
    seen = set()
    addons = []
    depth = 0
    while pending and depth < MAX_DEPTH:
        nxt = []
        for _src, f in pending:
            text = f.read_text(encoding="utf-8", errors="replace")
            for spec in re.findall(r"""from\s+['"]([^'"]+)['"]""", text) + \
                    re.findall(r"""import\s*\(\s*['"]([^'"]+)['"]""", text):
                if spec in seen or spec.startswith((".", "/")):
                    continue
                seen.add(spec)
                if spec == "three" or spec.startswith("three/"):
                    if spec.startswith("three/addons/"):
                        rel = spec[len("three/addons/"):]
                        addons.append(rel)
                        dest = VENDOR / "examples/jsm" / rel
                        nxt.append((spec, dest))
        # fetch addon files from the three tarball
        for rel in addons:
            dest = VENDOR / "examples/jsm" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            _extract_tar(tgz3, {f"package/examples/jsm/{rel}": dest})
        pending = [(s, f) for s, f in nxt if f.exists() and s.startswith("three/addons/")]
        addons = []
        depth += 1

    for f in sorted(VENDOR.rglob("*")):
        if f.is_file():
            print(f"vendored {f.relative_to(VENDOR.parent)} ({f.stat().st_size // 1024} KB)")
    print("done.")
    return 0


def _extract_and_read(tgz: bytes, suffix: str) -> bytes:
    with tarfile.open(fileobj=io.BytesIO(tgz), mode="r:gz") as tf:
        for m in tf.getmembers():
            if m.name.endswith(suffix):
                return tf.extractfile(m).read()
    raise KeyError(suffix)


if __name__ == "__main__":
    raise SystemExit(main())
