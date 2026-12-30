#!/usr/bin/env python3
"""Single-view lifting error vs lifted range / depression angle / box height on the 2026 development scene.

GT 2D boxes of 2026_Warehouse_020 (every 30th frame), height-prior lifting with class priors re-fitted on the scene
over all its views (radius fit not range-limited, as in the first tuning pass). Usage:
python scripts/tracking/range_analysis_2026.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from forksafe import eval_geometry as eg  # noqa: E402
from forksafe import mtmc  # noqa: E402
from forksafe.calibration import load_calibration  # noqa: E402
from forksafe.config import load_config  # noqa: E402
from forksafe.gt import load_gt  # noqa: E402

DEV = "D:/Lab/datasets/smartspaces/2026_Warehouse_020"


def stats(e: np.ndarray) -> str:
    return f"n {len(e):6d} p50 {np.median(e):6.2f} share<1.5m {np.mean(e < 1.5):.2f}" if len(e) else "n 0"


def main() -> int:
    cfg = load_config(dataset_root=DEV)
    cams = load_calibration(cfg.calibration)
    gt = load_gt(cfg.ground_truth, cfg.gt_cache, list(cams))
    pri, _, pxf = mtmc.load_geometry_params(REPO / "results/geometry_val.json")
    pri = eg.fit_priors_on_train(cams, gt, (0, gt.num_frames), 90, pri)
    L = eg.lift_all(cams, gt, (0, gt.num_frames), 30, "height_prior", pri, px_sigma_frac=pxf)
    camz = np.array([cams[gt.cameras[c]].center[2] for c in L["cam"]])
    rng = np.linalg.norm(L["xy"] - L["cam_xy"], axis=1)
    dep = np.degrees(np.arctan2(camz, rng))
    for c, name in ((0, "Person"), (1, "Forklift")):
        k = L["cls"] == c
        print(name, "all", stats(L["err"][k]))
        for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 40), (40, 1e9)):
            kk = k & (rng >= lo) & (rng < hi)
            print(f"  lifted range [{lo}, {hi}) m share {kk.sum() / k.sum():.3f}: {stats(L['err'][kk])}")
        for lo, hi in ((0, 3), (3, 6), (6, 10), (10, 90)):
            kk = k & (dep >= lo) & (dep < hi)
            print(f"  depression [{lo}, {hi}) deg: {stats(L['err'][kk])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
