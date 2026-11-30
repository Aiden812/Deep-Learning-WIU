"""List wheels in the gsplat PEP 503 index and show Windows builds. Run:
python recon3d/tools/probe_wheels.py"""
import re
import urllib.request

for url in [
    "https://docs.gsplat.studio/whl/gsplat/",
    "https://pypi.org/simple/gsplat/",
]:
    try:
        html = urllib.request.urlopen(url, timeout=30).read().decode(errors="replace")
        files = re.findall(r'href="[^"]*?([^"/#]+\.whl)', html)
        win = sorted(set(f for f in files if "win" in f.lower()))
        cu128 = sorted(set(f for f in files if "cu128" in f.lower()))
        print(f"== {url}\n   {len(files)} wheels total, {len(win)} windows")
        for f in (win or files)[-40:]:
            print("   ", f[:150])
        if win and cu128:
            print("   --- cu128 windows:")
            for f in cu128:
                if f in win:
                    print("   ", f[:150])
    except Exception as exc:
        print(f"== {url} FAIL {type(exc).__name__} {getattr(exc, 'code', '')}")
