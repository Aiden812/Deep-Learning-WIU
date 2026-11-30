"""Publish only registered, measured scene points; no fitting, depth inference or screening."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import colmap_io


def publish(job: Path) -> None:
    out = job / 'out'
    metrics = json.loads((out / 'pose_metrics.json').read_text('utf-8'))
    xyz, _ = colmap_io.read_points_ply(out / 'points.ply')
    backend = metrics['backend']
    if (backend not in ('arkit', 'colmap') or len(xyz) < 50 or not np.isfinite(xyz).all()
            or not np.ptp(xyz, axis=0).any()):
        raise ValueError('Not enough usable 3D points. Capture slowly from overlapping angles.')
    scale = 'metric' if backend == 'arkit' else 'arbitrary'
    note = 'Capture geometry only. Screening was not run in this preview.'
    result = dict(status='done', mode='preview', representation='point_cloud',
                  point_count=len(xyz), pose_backend=backend, scale_source=scale,
                  registered_pct=round(metrics['registered_frac'] * 100, 1), boxes=[], note=note)
    metrics.update(mode='preview', representation='point_cloud', point_count=len(xyz),
                   scale_source=scale)
    for name, obj in [('boxes', {'scale_source': scale, 'boxes': []}),
                      ('metrics', metrics), ('result', result)]:
        (out / f'{name}.json').write_text(json.dumps(obj, indent=1), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    try:
        publish(parser.parse_args().job)
    except (ValueError, OSError, KeyError) as exc:
        sys.exit(f'ERROR: preview: {exc}')
