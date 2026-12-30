#!/usr/bin/env python3
"""Safety alerts on Warehouse_015 val (frames 4500-5399) from GT-box tracks (upper bound), no tuning here.

Forklift rule: the forklifts are parked, so there are no GT events and every alert is a false alarm
(false alarms per camera-hour, design E7). Moving-robot rule (Transporter + NovaCarter as vehicles), a separate
result: event P/R/F1/lead time. (k, n) are the values chosen on 2026_Warehouse_020 (read from
results/safety_dev_020_gtbox.json); footprints = mean GT footprint of each class on the training segment.
Tracking parameters: results/tracking_tuning_gtbox_val.json. Usage: python scripts/tracking/safety_w015_val.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from forksafe import mtmc  # noqa: E402
from forksafe.calibration import load_calibration  # noqa: E402
from forksafe.config import load_config  # noqa: E402
from forksafe.gt import CLASS_ID, load_gt  # noqa: E402
from forksafe.safety import SafetyRule, gt_conflict_events  # noqa: E402
from forksafe.safety_eval import (  # noqa: E402
    alerts_from_conflicts,
    assign_tracks,
    footprint_from_gt,
    match_events,
    pair_conflicts,
)
from forksafe.splits import TRAIN, VAL  # noqa: E402

STEP = 3


def main() -> int:
    cfg = load_config()
    cams = load_calibration(cfg.calibration)
    gt = load_gt(cfg.ground_truth, cfg.gt_cache, list(cams))
    names = list(cams)
    best = json.loads((REPO / "results/tracking_tuning_gtbox_val.json").read_text())["best"]
    kn = json.loads((REPO / "results/safety_dev_020_gtbox.json").read_text())["best_kn"]
    pc = mtmc.make_config(REPO / "results/geometry_val.json", STEP, overrides=best)
    frames = mtmc.eval_frames(VAL, STEP)
    out = mtmc.run_tracking([cams[n] for n in names], mtmc.gt_box_detections(gt, names, frames), pc)
    assign = assign_tracks(gt, out, mtmc.DET_CLASS_IDS)
    rule10 = SafetyRule(fps=30.0 / STEP)
    res = {
        "scene": "Warehouse_015",
        "frames": list(VAL),
        "input": "GT 2D boxes as detections (upper bound), tracking params tuned on this val segment",
        "kn_from_2026_Warehouse_020": kn,
        "cameras": len(names),
        "rules": {},
    }
    for tag, vehicles in (("forklift", ("Forklift",)), ("robots", ("Transporter", "NovaCarter"))):
        foot = {CLASS_ID[v]: footprint_from_gt(gt, v, TRAIN) for v in vehicles}
        events, gst = gt_conflict_events(gt, SafetyRule(), vehicles, VAL)
        pcf = pair_conflicts(out, rule10, foot, vehicles)
        alerts = alerts_from_conflicts(pcf, out.frames, kn["k"], kn["n"])
        r = match_events(alerts, events, assign, out.frames, n_cameras=len(names))
        r.pop("alert_matched")
        res["rules"][tag] = {"vehicles": vehicles, "footprints": foot, "gt_stats": gst, "system": pcf.stats, **r}
        print(
            f"{tag}: GT events {r['gt_events']} alerts {r['alerts']} recall {r['recall']:.3f} "
            f"precision {r['precision']:.3f} lead p50 {r['lead_s_median']:.2f} s false alarms {r['false_alarms']} "
            f"({r['false_alarms_per_camera_hour']:.1f} per camera-hour)"
        )
    (REPO / "results/safety_w015_val_gtbox.json").write_text(json.dumps(res, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
