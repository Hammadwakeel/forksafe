#!/usr/bin/env python3
"""Training-segment analysis behind the occluded-foot check of ``association.AssocParams`` (Warehouse_015).

Person GT boxes (frames 0-4499, every 30th, height >= 10 px): single-view floor error of the bottom-centre lift
binned by the ratio box height / image height of a standing person of the prior height at the lifted point,
and for boxes whose bottom touches the image border. Usage: python scripts/tracking/foot_check_train.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from forksafe import mtmc  # noqa: E402
from forksafe.association import foot_height_ratio  # noqa: E402
from forksafe.calibration import load_calibration  # noqa: E402
from forksafe.config import load_config  # noqa: E402
from forksafe.gt import load_gt  # noqa: E402
from forksafe.lifting import axis_points, truncation_flags  # noqa: E402
from forksafe.splits import TRAIN  # noqa: E402


def stats(e: np.ndarray) -> str:
    if not len(e):
        return "n 0"
    return f"n {len(e):6d} p50 {np.median(e):.3f} p90 {np.percentile(e, 90):.3f} >1.5m {np.mean(e > 1.5):.3f}"


def main() -> int:
    cfg = load_config()
    cams = load_calibration(cfg.calibration)
    gt = load_gt(cfg.ground_truth, cfg.gt_cache, list(cams))
    priors, _, _ = mtmc.load_geometry_params(REPO / "results/geometry_val.json")
    h = priors[0].height
    xyxy = gt.box_xyxy.astype(float)
    m = (gt.box_frame >= TRAIN[0]) & (gt.box_frame < TRAIN[1]) & (gt.box_frame % 30 == 0)
    m &= (gt.cls[gt.box_obj] == 0) & ((xyxy[:, 3] - xyxy[:, 1]) >= 10)
    err, ratio, bcut = [], [], []
    for ci, cid in enumerate(gt.cameras):
        sel = np.flatnonzero(m & (gt.box_cam == ci))
        if not len(sel):
            continue
        cam, box = cams[cid], xyxy[sel]
        b, _ = axis_points(cam, box, True)
        pb = cam.image_to_plane(b, 0.0)
        err.append(np.linalg.norm(pb - gt.loc[gt.box_obj[sel], :2], axis=1))
        ratio.append(foot_height_ratio(cam, box, pb, np.full(len(pb), h)))
        bcut.append(truncation_flags(box, cam.width, cam.height)[3])
    err, ratio, bcut = map(np.concatenate, (err, ratio, bcut))
    print(f"person views: {len(err)}; prior height {h:.3f} m")
    for lo, hi in [(0, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 0.9), (0.9, 1.15), (1.15, 99)]:
        k = (ratio >= lo) & (ratio < hi) & ~bcut
        print(f"ratio [{lo:4.2f}, {hi:5.2f}) share {k.mean():.3f}: {stats(err[k])}")
    print(f"bottom on image border  share {bcut.mean():.3f}: {stats(err[bcut])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
