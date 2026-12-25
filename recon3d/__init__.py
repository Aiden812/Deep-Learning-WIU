"""recon3d: phone video -> camera poses -> textured surface -> anomaly boxes in 3D.

Stages (each runs as its own subprocess; see orchestrator.py):
  stage_extract  video (+ optional ARKit/LiDAR bundle) -> frames/ + frames_manifest.json
  stage_detect   selected frames x the existing YOLO detector -> detect_boxes.json
  stage_poses    ARKit poses (LiDAR path) or pycolmap SfM (video-only path) -> out/cameras.json,
                 out/points.ply, out/colmap/
  stage_surface  multi-view depth -> fused, textured mesh -> out/mesh.glb, out/mesh.ply, out/metrics.json
  stage_train    (only without the depth model) gsplat 3DGS (or Brush fallback) -> out/model.ply, out/depth/*.npy, out/metrics.json
  stage_lift     2D tracks -> back-projection -> 3D OBBs -> out/boxes.json (+ anomaly attr in ply)

The public HTTP surface (service.py) is attached to both prototype servers when RECON=1:
  POST /api/recon                multipart: files=<video>, arkit=<zip, optional>
  GET  /api/recon/{id}/status    JSON progress/result
  GET  /recon-assets/{id}/...    mesh.glb, boxes.json, metrics.json, viewer
"""
