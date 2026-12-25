"""CPU regression tests for truthful previews and legacy detailed-job compatibility."""
from __future__ import annotations

import asyncio
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recon3d import colmap_io, jobstore, orchestrator
from recon3d.stage_preview import publish


def _fixture(job: Path, backend="colmap", count=100):
    out = job / "out"
    out.mkdir()
    xyz = np.random.default_rng(7).normal(size=(count, 3)).astype(np.float32)
    colmap_io.write_points_ply(out / "points.ply", xyz, np.full((count, 3), 160, np.uint8))
    (out / "pose_metrics.json").write_text(json.dumps({
        "backend": backend, "registered_frac": 0.875, "init_points": count,
    }), encoding="utf-8")
    return out


def test_preview_publishes_real_cloud_without_screening():
    for backend, scale in [("colmap", "arbitrary"), ("arkit", "metric")]:
        with tempfile.TemporaryDirectory() as td:
            job = Path(td)
            out = _fixture(job, backend)
            original = (out / "points.ply").read_bytes()
            publish(job)
            result = json.loads((out / "result.json").read_text("utf-8"))
            assert result["representation"] == "point_cloud"
            assert result["mode"] == "preview" and result["point_count"] == 100
            assert result["scale_source"] == scale and result["registered_pct"] == 87.5
            assert result["boxes"] == [] and "not run" in result["note"]
            assert (out / "points.ply").read_bytes() == original
            assert not (out / "model.ply").exists()


def test_preview_rejects_invalid_or_unmeasured_points():
    for backend, count in [("synthetic", 100), ("arkit", 0), ("colmap", 49)]:
        with tempfile.TemporaryDirectory() as td:
            job = Path(td)
            out = _fixture(job, backend, count)
            try:
                publish(job)
            except ValueError as exc:
                assert "Not enough usable 3D points" in str(exc)
            else:
                raise AssertionError("Invalid preview was published")
            assert not (out / "result.json").exists()


def test_plan_follows_the_pipeline_a_job_ran_with():
    from unittest.mock import patch
    from recon3d import config
    surface = ["extract", "detect", "poses", "surface", "lift"]
    keys = lambda job: [step[0] for step in orchestrator._plan(job)[0]]  # noqa: E731
    with tempfile.TemporaryDirectory() as td, patch.object(config, "surface_ready", lambda: True):
        job = Path(td)
        jobstore.write_meta(job, mode="detailed", status="queued")
        assert keys(job) == surface
        jobstore.write_meta(job, status="done")                  # built before the surface pipeline
        assert "train" in keys(job)
        jobstore.write_meta(job, pipeline="surface")
        assert keys(job) == surface
        with patch.object(config, "surface_ready", lambda: False):
            assert keys(job) == surface
        jobstore.write_meta(job, mode="preview")
        assert keys(job) == ["extract", "poses", "preview"]


def test_preview_plan_skips_expensive_fitting_and_preserves_legacy():
    with tempfile.TemporaryDirectory() as td:
        job = Path(td)
        jobstore.write_meta(job, mode="preview")
        plan, _ = orchestrator._plan(job)
        assert [step[0] for step in plan] == ["extract", "poses", "preview"]
        for mode in ["detailed", None]:
            jobstore.write_meta(job, mode=mode, status="done")
            plan, _ = orchestrator._plan(job)
            assert [step[0] for step in plan] == [
                "extract", "detect", "poses", "mask", "geometry", "train", "mesh", "lift",
            ]


def test_api_mode_and_result_url_contract():
    # Never start the real worker or touch stored user scans in this contract test.
    from unittest.mock import patch
    from fastapi import UploadFile
    from recon3d import config, service

    with tempfile.TemporaryDirectory() as td, \
            patch.object(config, "JOBS_ROOT", Path(td)), \
            patch.object(service, "_ensure_worker"), \
            patch.object(orchestrator, "enqueue") as enqueue:
        for requested, expected, filename in [
            ("", "preview", "points.ply"),
            ("preview", "preview", "points.ply"),
            ("detailed", "detailed", "model.ply"),
            ("fast", "detailed", "model.ply"),
        ]:
            upload = UploadFile(filename="capture.mp4", file=io.BytesIO(b"test-video"))
            reply = asyncio.run(service.recon_start(files=[upload], arkit=None, mode=requested))
            job = jobstore.job_dir(reply["job_id"])
            assert job is not None
            meta = jobstore.read_meta(job)
            assert meta["mode"] == expected and meta["fast"] == (requested == "fast")
            enqueue.assert_called_with(job)
            jobstore.write_meta(job, status="done")
            status = asyncio.run(service.recon_status(job.name))
            assert status["result"]["mode"] == expected
            assert status["result"]["ply_url"].endswith("/out/" + filename)
            assert status["overall"] == 100
            upload.file.close()


if __name__ == "__main__":
    for name, test in sorted(list(globals().items())):
        if name.startswith("test_") and callable(test):
            test()
            print(f"PASS {name}")
