#!/usr/bin/env python3
"""Coordinate-descent tuning of association + tracker parameters on GT 2D boxes (upper-bound input).

Tuning data: Warehouse_015 validation segment only (frames 4500-5399), every ``--step``-th frame (3 = the
design's 10 FPS), all cameras. Objective: class-agnostic BEV HOTA (1 m). Association parameters are tuned
first (tracker at defaults), then tracker parameters on the cached clusters of the best association.
Every evaluated configuration is written to the output JSON. At most 2 worker processes.

Usage: python scripts/tracking/tune_bev.py [--step 3] [--rounds 2] [--out results/tracking_tuning_gtbox_val.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from forksafe import mtmc  # noqa: E402
from forksafe.splits import VAL  # noqa: E402

ASSOC_GRID = {
    "assoc.extra_sigma": [0.1, 0.25, 0.4, 0.6],
    "assoc.gate_chi2": [5.99, 9.21, 13.8, 20.0, 30.0],
    "assoc.max_dist[0]": [1.0, 1.5, 2.5, 4.0],
    "assoc.min_height_ratio": [0.75, 0.85, 0.9, 0.95],
    "assoc.unreliable_ray_sigma": [1.0, 2.0, 4.0],
    "assoc.unreliable_score": [0.3, 0.6],
    "assoc.merge": [True, False],
}
TRACKER_GRID = {
    "tracker.n_init": [1, 2, 3, 5, 8, 12],
    "tracker.max_age_s": [0.5, 1.0, 2.0, 4.0],
    "tracker.coast_s": [0.0, 0.2, 0.5],
    "tracker.accel_sigma[0]": [1.0, 2.0, 4.0],
    "tracker.gate_chi2": [9.21, 13.8, 25.0],
    "tracker.max_dist[0]": [1.0, 1.5, 2.5],
    "tracker.ocr_dist": [0.5, 1.0, 2.0],
    "tracker.meas_floor_sigma": [0.05, 0.15, 0.3],
}

_STATE: dict = {}


def _init(step: int) -> None:
    from forksafe.calibration import load_calibration
    from forksafe.config import load_config
    from forksafe.gt import load_gt

    cfg = load_config()
    cams = load_calibration(cfg.calibration)
    gt = load_gt(cfg.ground_truth, cfg.gt_cache, list(cams))
    names = list(cams)
    frames = mtmc.eval_frames(VAL, step)
    _STATE.update(cams=[cams[n] for n in names], names=names, gt=gt, frames=frames, step=step, cache={})


def _clusters(assoc_over: dict):
    key = json.dumps(assoc_over, sort_keys=True)
    if key not in _STATE["cache"]:
        _STATE["cache"].clear()  # keep one association result in memory
        cfg = mtmc.make_config(REPO / "results/geometry_val.json", _STATE["step"], overrides=assoc_over)
        src = mtmc.gt_box_detections(_STATE["gt"], _STATE["names"], _STATE["frames"])
        _STATE["cache"][key] = mtmc.cluster_frames(_STATE["cams"], src, cfg)
    return _STATE["cache"][key]


def evaluate(overrides: dict) -> dict:
    t = time.time()
    assoc_over = {k: v for k, v in overrides.items() if k.startswith("assoc.")}
    cl = _clusters(assoc_over)
    cfg = mtmc.make_config(REPO / "results/geometry_val.json", _STATE["step"], overrides=overrides)
    out = mtmc.track_clusters(cl, cfg.tracker)
    res = mtmc.evaluate_tracking(_STATE["gt"], out)
    keep = ("HOTA", "DetA", "AssA", "LocA", "IDF1", "MOTA", "IDSW", "CLR_FP", "CLR_FN", "num_gt_ids", "num_pr_ids")
    return {
        "overrides": overrides,
        "HOTA": res["all"]["HOTA"],
        "metrics": {k: {m: float(v[m]) for m in keep if m in v} for k, v in res.items()},
        "seconds": time.time() - t,
    }


def descend(pool, base: dict, grid: dict, rounds: int, log: list) -> dict:
    best = dict(base)
    best_score = None
    for r in range(rounds):
        changed = False
        for key, values in grid.items():
            cands = [{**best, key: v} for v in values]
            # group by association so each worker reuses its cluster cache
            results = list(pool.map(evaluate, cands))
            for res in results:
                res["round"] = r
                log.append(res)
                val = res["overrides"][key]
                print(f"r{r} {key}={val!s:6s} HOTA {res['HOTA']:.4f} ({res['seconds']:.0f}s)", flush=True)
            top = max(results, key=lambda x: x["HOTA"])
            if best_score is None or top["HOTA"] > best_score + 1e-4:
                if best.get(key) != top["overrides"][key]:
                    changed = True
                best, best_score = dict(top["overrides"]), top["HOTA"]
        if not changed:
            break
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", default=str(REPO / "results/tracking_tuning_gtbox_val.json"))
    ap.add_argument("--init", default=None, help="continue from a previous output (its best + runs)")
    args = ap.parse_args()
    log: list = []
    start: dict = {}
    if args.init:
        prev = json.loads(Path(args.init).read_text())
        start, log = dict(prev["best"]), list(prev["runs"])
    # association grid: one worker per association candidate (cluster cache per process)
    with ProcessPoolExecutor(max_workers=2, initializer=_init, initargs=(args.step,)) as pool:
        best = descend(pool, start, ASSOC_GRID, args.rounds, log)
    # tracker grid: clusters of the best association are cached per worker
    with ProcessPoolExecutor(max_workers=2, initializer=_init, initargs=(args.step,)) as pool:
        best = descend(pool, best, TRACKER_GRID, args.rounds, log)
        final = pool.submit(evaluate, best).result()
    out = {
        "data": "Warehouse_015 val segment (frames 4500-5399), GT 2D boxes as detections (upper bound), all cameras",
        "step": args.step,
        "objective": "class-agnostic BEV HOTA, 1 m",
        "grids": {"assoc": ASSOC_GRID, "tracker": TRACKER_GRID},
        "best": best,
        "best_result": final,
        "runs": log,
        "note": "grids were extended at their edges (gate_chi2 20/30, max_dist[0] 4, min_height_ratio 0.95, "
        "n_init 8/12) after the first descent; the second descent started from the first best (--init)",
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("best", best, "HOTA", final["HOTA"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
