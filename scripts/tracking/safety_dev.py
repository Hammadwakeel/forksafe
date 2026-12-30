#!/usr/bin/env python3
"""Safety pipeline on the 2026 development scene (2026_Warehouse_020), GT 2D boxes as detections (upper bound).

Steps: lifting + association + BEV tracking of Person and Forklift on all 16 cameras at 10 FPS (every 3rd frame
of the whole recording) -> system alerts (design §3.5 rule + k-of-n hysteresis) -> event matching against the
GT events of the same scene. Selection rule for (k, n), fixed before running: maximum event F1 on this scene;
ties -> larger median lead time, then smaller n. Never run on 2026_Warehouse_006 (test scene).

Geometry on 2026 scenes: class priors re-fitted on this development scene (``fit_priors_on_train`` over all of
its frames, every 90th), fusion parameters from the Warehouse_015 training fit. Association/tracker parameters:
the Warehouse_015-tuned values (``--base``) plus the overrides given with ``--set key=value``.

Usage:
  python scripts/tracking/safety_dev.py --base results/tracking_tuning_gtbox_val.json [--set assoc.ray_sigma[0]=20]
      [--out results/safety_dev_020_gtbox.json] [--tag name]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PRIOR_FIT_RANGE = 20.0  # m, 2026 scenes: radius fitted on views lifted within 20 m (see eval_geometry)
sys.path.insert(0, str(REPO))

from forksafe import eval_geometry as eg  # noqa: E402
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

DEV = Path("D:/Lab/datasets/smartspaces/2026_Warehouse_020")
CLASSES = (0, 1)  # Person, Forklift
STEP = 3
KN = [(k, n) for n in range(1, 11) for k in range(1, n + 1)]


def parse_val(v: str):
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(DEV))
    ap.add_argument("--base", default=str(REPO / "results/tracking_tuning_gtbox_val.json"))
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--out", default=str(REPO / "results/safety_dev_020_gtbox.json"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--oracle", action="store_true", help="GT trajectories as tracks (isolates the alert rule)")
    args = ap.parse_args()
    if "2026_Warehouse_006" in args.dataset:
        print("2026_Warehouse_006 is the test scene: not used for development")
        return 2

    t0 = time.time()
    cfg = load_config(dataset_root=args.dataset)
    cams = load_calibration(cfg.calibration)
    gt = load_gt(cfg.ground_truth, cfg.gt_cache, list(cams))
    names = list(cams)
    overrides = dict(json.loads(Path(args.base).read_text())["best"]) if args.base else {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        overrides[k] = parse_val(v)
    pc = mtmc.make_config(REPO / "results/geometry_val.json", STEP, overrides=overrides)
    pc.priors = eg.fit_priors_on_train(cams, gt, (0, gt.num_frames), 90, pc.priors, max_range=PRIOR_FIT_RANGE)
    frames = mtmc.eval_frames((0, gt.num_frames), STEP)

    akey = json.dumps({k: v for k, v in overrides.items() if k.startswith("assoc.")}, sort_keys=True)
    h = hashlib.sha1((akey + args.dataset).encode()).hexdigest()[:10]
    cache = cfg.cache_dir / f"clusters_{Path(args.dataset).name.lower()}_{h}.pkl"
    if args.oracle:
        clusters = []
    elif cache.exists():
        clusters = pickle.loads(cache.read_bytes())
    else:
        src = mtmc.gt_box_detections(gt, names, frames, classes=CLASSES)
        clusters = mtmc.cluster_frames([cams[n] for n in names], src, pc)
        cache.write_bytes(pickle.dumps(clusters))
    t1 = time.time()
    if args.oracle:
        gids, gcls, gxy = mtmc.gt_sequence_parts(gt, frames, CLASSES)
        out = mtmc.TrackingOutput(frames, gids, gcls, gxy)
    else:
        out = mtmc.track_clusters(clusters, pc.tracker)
    track = mtmc.evaluate_tracking(gt, out, classes=CLASSES)
    t2 = time.time()

    rule30 = SafetyRule()
    gt_events, gt_stats = gt_conflict_events(gt, rule30, ("Forklift",))
    rule10 = SafetyRule(fps=30.0 / STEP)
    foot = {CLASS_ID["Forklift"]: footprint_from_gt(gt, "Forklift")}
    assign = assign_tracks(gt, out, CLASSES)
    pc_all = pair_conflicts(out, rule10, foot)
    grid = []
    for k, n in KN:
        alerts = alerts_from_conflicts(pc_all, out.frames, k, n)
        r = match_events(alerts, gt_events, assign, out.frames, n_cameras=len(names))
        grid.append({"k": k, "n": n, **{m: r[m] for m in r if m not in ("per_event", "alert_matched")}})

    def key(g):
        f1 = g["f1"] if np.isfinite(g["f1"]) else -1
        lead = g["lead_s_median"] if np.isfinite(g["lead_s_median"]) else -99
        return (round(f1, 6), lead, -g["n"])

    best = max(grid, key=key)
    alerts = alerts_from_conflicts(pc_all, out.frames, best["k"], best["n"])
    best_full = match_events(alerts, gt_events, assign, out.frames, n_cameras=len(names))
    # diagnostic: were the event's person and forklift tracked (assigned to some track) during the event?
    sidx = {int(f): i for i, f in enumerate(out.frames.tolist())}
    for pe in best_full["per_event"]:
        st = [sidx[f] for f in range(pe["start"] - pe["start"] % STEP, pe["end"] + 1, STEP) if f in sidx]
        gp = [any(v == pe["person_id"] for v in assign[i].values()) for i in st]
        gv = [any(v == pe["vehicle_id"] for v in assign[i].values()) for i in st]
        pe["person_tracked_frac"] = float(np.mean(gp)) if st else float("nan")
        pe["vehicle_tracked_frac"] = float(np.mean(gv)) if st else float("nan")
        pe["both_tracked_frac"] = float(np.mean(np.array(gp) & np.array(gv))) if st else float("nan")
    pev = best_full["per_event"]
    coverage = {
        "events_both_tracked_any_step": int(sum(1 for p in pev if p["both_tracked_frac"] > 0)),
        "events_vehicle_tracked_any_step": int(sum(1 for p in pev if p["vehicle_tracked_frac"] > 0)),
        "events_person_tracked_any_step": int(sum(1 for p in pev if p["person_tracked_frac"] > 0)),
        "events": len(pev),
    }
    res = {
        "scene": Path(args.dataset).name,
        "event_tracking_coverage": coverage,
        "input": "GT 3D trajectories as tracks (oracle)"
        if args.oracle
        else "GT 2D boxes as detections (upper bound of the pipeline, not a system result)",
        "tag": args.tag,
        "step": STEP,
        "classes": [int(c) for c in CLASSES],
        "overrides": overrides,
        "priors": {int(c): vars(p) for c, p in pc.priors.items()},
        "footprint_forklift_m": foot[CLASS_ID["Forklift"]],
        "tracking": track,
        "gt_event_stats": gt_stats,
        "system_conflict_stats": pc_all.stats,
        "kn_selection": "max F1, ties: larger median lead time, then smaller n",
        "best_kn": {"k": best["k"], "n": best["n"]},
        "best": {m: v for m, v in best_full.items() if m != "alert_matched"},
        "alerts_best": [a.as_dict() | {"matched": bool(mt)} for a, mt in zip(alerts, best_full["alert_matched"])],
        "grid": grid,
        "seconds": {"cluster": t1 - t0, "track_eval": t2 - t1, "total": time.time() - t0},
    }
    Path(args.out).write_text(json.dumps(res, indent=2, default=float))
    tr = {c: {m: round(v[m], 3) for m in ("HOTA", "DetA", "AssA", "IDF1", "IDSW")} for c, v in track.items()}
    print("tracking", tr)
    b = best_full
    print(
        f"best k={best['k']} n={best['n']}: events {b['gt_events']} alerts {b['alerts']} recall {b['recall']:.3f} "
        f"precision {b['precision']:.3f} F1 {b['f1']:.3f} lead p50 {b['lead_s_median']:.2f} s "
        f"FA/cam-h {b['false_alarms_per_camera_hour']:.2f}  ({time.time() - t0:.0f} s)"
    )
    print("event coverage", coverage)
    return 0


if __name__ == "__main__":
    sys.exit(main())
