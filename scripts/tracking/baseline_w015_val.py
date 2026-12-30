#!/usr/bin/env python3
"""Per-camera IoU tracking + naive merge (design E6 baseline) on Warehouse_015 val, GT boxes (upper bound).

Small grid tuned on the same data as the BEV tracker (fair comparison): merge_dist x min_iou x max_age.
Output: results/tracking_baseline_gtbox_val.json. Usage: python scripts/tracking/baseline_w015_val.py
"""

import itertools
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from forksafe import mtmc  # noqa: E402
from forksafe.baseline import BaselineParams, run_baseline  # noqa: E402
from forksafe.calibration import load_calibration  # noqa: E402
from forksafe.config import load_config  # noqa: E402
from forksafe.gt import load_gt  # noqa: E402
from forksafe.splits import VAL  # noqa: E402


def main() -> int:
    cfg = load_config()
    cams = load_calibration(cfg.calibration)
    gt = load_gt(cfg.ground_truth, cfg.gt_cache, list(cams))
    names = list(cams)
    frames = mtmc.eval_frames(VAL, 3)
    runs = []
    for md, iou, age in itertools.product((0.5, 0.75, 1.0), (0.2, 0.3, 0.5), (5, 10, 20)):
        p = BaselineParams(min_iou=iou, max_age=age, merge_dist=md)
        out = run_baseline([cams[n] for n in names], mtmc.gt_box_detections(gt, names, frames), p)
        r = mtmc.evaluate_tracking(gt, out)
        runs.append({"params": vars(p), "metrics": r})
        print(vars(p), {k: round(float(r["all"][k]), 3) for k in ("HOTA", "AssA", "IDF1", "IDSW")}, flush=True)
    best = max(runs, key=lambda x: x["metrics"]["all"]["HOTA"])
    out = {"data": "Warehouse_015 val, every 3rd frame, GT 2D boxes (upper bound)", "best": best, "runs": runs}
    (REPO / "results/tracking_baseline_gtbox_val.json").write_text(json.dumps(out, indent=2, default=float))
    print("best", best["params"], {k: round(float(best["metrics"]["all"][k]), 3) for k in ("HOTA", "IDF1", "IDSW")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
