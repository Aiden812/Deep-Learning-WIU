"""Environment knobs for recon3d (same style as the servers' VIDEO_*/DEMO_* variables)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RECON_DIR = Path(__file__).resolve().parent
JOBS_ROOT = Path(os.environ.get("RECON_JOBS", REPO / "data" / "recon"))
VIEWER_DIR = RECON_DIR / "viewer"

_OFF = {"0", "off", "false", "no"}


def enabled() -> bool:
    """3D reconstruction is opt-in: RECON=1 in the server's environment turns it on."""
    return os.environ.get("RECON", "0").strip().lower() not in _OFF


def _num(name: str, default, cast):
    try:
        return cast(os.environ.get(name, default))
    except ValueError:
        return cast(default)


# Interpreter that can import gsplat/pycolmap (the recon venv). stage_detect uses the *server*
# interpreter instead, because that is where the trained detector lives.
RECON_PY = os.environ.get("RECON_PY") or str(
    (RECON_DIR / ".venv" / ("Scripts" if os.name == "nt" else "bin") / "python.exe"
     if os.name == "nt" else RECON_DIR / ".venv" / "bin" / "python")
)
if not Path(RECON_PY).exists():
    RECON_PY = sys.executable

# Capture selection
MAX_VIEWS = _num("RECON_MAX_VIEWS", 200, int)      # frames given to SfM + training
FRAME_SIDE = _num("RECON_FRAME_SIDE", 1024, int)   # long side of stored frames for SfM/train

# Pose quality gate (video path): both must hold or the job falls back to "3D unavailable"
REG_MIN = _num("RECON_REG_MIN", 0.60, float)
REPROJ_MAX = _num("RECON_REPROJ_MAX", 1.5, float)  # px

# Training
TRAINER = os.environ.get("RECON_TRAINER", "gsplat").strip().lower()
# Universal Brush CLI (no CUDA build needed): recon3d/tools/get_brush.py downloads the
# prebuilt binary; auto-fallback trainer when the gsplat wheel can't run on this GPU.
BRUSH_EXE = Path(os.environ.get("RECON_BRUSH", str(RECON_DIR / "bin" / "brush" / "brush_app.exe")))
# Spirula Studio (preferred over brush when present): single Vulkan binary, own rasterizer,
# MCMC-style densification, distraction robustness + floater suppression — good for the
# moving-mouth problem. Release zip unpacked into recon3d/bin/spirula/ (see tools/get_spirula.py).
SPIRULA_EXE = Path(os.environ.get("RECON_SPIRULA", str(RECON_DIR / "bin" / "spirula" / "spirula.exe")))
# spirula stores its model cache in %LOCALAPPDATA%\spirula-studio and licence
# acceptances in %APPDATA%\spirula-studio\gui.conf. When we run headless the GUI
# dialog can't appear, and under a locked-down service account those AppData
# writes can fail outright — which hard-fails the run. Point both vars at a
# workspace copy instead; spirula writes gui.conf there and never blocks.
SPIRULA_APPDATA = Path(os.environ.get("RECON_SPIRULA_APPDATA", str(RECON_DIR / ".appdata")))
# V2 surface-first stages (each needs the spirula binary + its onnx models cached).
GEOMETRY_STAGE = os.environ.get("RECON_GEOMETRY", "1").strip() not in ("0", "off", "false")
MESH_STAGE = os.environ.get("RECON_MESH", "1").strip() not in ("0", "off", "false")
# BiRefNet subject masks: ~10 extra minutes, near-worthless on extreme face
# close-ups (subject == whole frame) but pays off on wider captures — opt-in.
MASK_STAGE = os.environ.get("RECON_MASK", "0").strip() in ("1", "on", "true")
# Mouth-only mode: per-frame mouth masks during training (segment mode) and the
# matching mesh crop in stage_mesh. Same switch stage_train reads.
MOUTH_MASKS = os.environ.get("RECON_MOUTH_ONLY", "1").strip() not in ("0", "off", "false")
# 2DGS disc splats + meshing-tuned preset read far better than classic 3dgs boxes.
SPIRULA_PRESET = os.environ.get("RECON_SPIRULA_PRESET", "meshing")
SPIRULA_PRIMITIVE = os.environ.get("RECON_SPIRULA_PRIMITIVE", "2dgs")
# splats farther than (tol_scale * radius + tol_min_frac * mesh_diag) from the
# TSDF mesh are dropped as floaters (opacity pruning alone keeps confident ones).
SURF_TOL_SCALE = _num("RECON_SURF_TOL_SCALE", 3.0, float)
SURF_TOL_MIN_FRAC = _num("RECON_SURF_TOL_MIN", 0.004, float)


def spirula_env() -> dict:
    """Environment for spirula children: AppData redirected into the workspace."""
    env = dict(os.environ)
    (SPIRULA_APPDATA / "Roaming").mkdir(parents=True, exist_ok=True)
    (SPIRULA_APPDATA / "Local").mkdir(parents=True, exist_ok=True)
    env["APPDATA"] = str(SPIRULA_APPDATA / "Roaming")
    env["LOCALAPPDATA"] = str(SPIRULA_APPDATA / "Local")
    return env
ITERS = _num("RECON_ITERS", 30000, int)
INIT_POINTS = _num("RECON_INIT_POINTS", 200_000, int)
DEPTH_LOSS = _num("RECON_DEPTH_LOSS", 0.05, float)  # weight of LiDAR depth loss (ARKit path only)

# Lifting
MIN_TRACK_VIEWS = _num("RECON_MIN_TRACK_VIEWS", 3, int)
MAX_BOXES = _num("RECON_MAX_BOXES", 10, int)
BOX_MAX_M = _num("RECON_BOX_MAX_MM", 15.0, float) / 1000.0   # sanity clamp, metric scale only

# Job lifecycle
JOB_TIMEOUT = _num("RECON_TIMEOUT", 18000, int)    # seconds per job, all stages together
KEEP_JOBS = _num("RECON_KEEP_JOBS", 20, int)       # finished jobs kept on disk
MAX_VIDEO_MB = _num("RECON_MAX_VIDEO_MB", os.environ.get("VIDEO_MAX_MB", "300"), int)
