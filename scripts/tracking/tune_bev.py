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
PRIOR_FIT_RANGE = 20.0  # m, 2026 scenes: radius fitted on views lifted within 20 m (see eval_geometry)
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


DEV2026 = {
    "dataset": "D:/Lab/datasets/smartspaces/2026_Warehouse_020",
    "frames": (0, 3000),  # first third of the development scene, for speed
    "classes": (0, 1),
    "objective": "mean of Person and Forklift BEV HOTA (1 m)",
}
DEV_ASSOC_GRID = {
    "assoc.max_range[0]": [20.0, 30.0, 40.0, 1e9],
    "assoc.max_range[1]": [10.0, 15.0, 20.0, 30.0, 1e9],
    "assoc.min_box_h": [0.0, 30.0, 60.0],
    "assoc.min_height_ratio": [0.85, 0.9],
    "assoc.ray_sigma[1]": [0.0, 2.0, 5.0],
    "assoc.max_dist[1]": [2.0, 3.0, 5.0],
    "assoc.reliable_range[0]": [15.0, 25.0, 40.0, 1e9],
    "assoc.reliable_range[1]": [10.0, 15.0, 20.0, 1e9],
}
DEV_TRACKER_GRID = {
    "tracker.n_init": [3, 5, 8],
    "tracker.max_age_s": [1.0, 2.0, 4.0],
    "tracker.max_dist[1]": [1.5, 3.0, 5.0],
    "tracker.accel_sigma[1]": [0.5, 1.0, 2.0],
}


def _init(step: int, scene: str = "w015") -> None:
    from forksafe import eval_geometry as eg
    from forksafe.calibration import load_calibration
    from forksafe.config import load_config
    from forksafe.gt import load_gt

    dev = scene == "dev2026"
    cfg = load_config(dataset_root=DEV2026["dataset"]) if dev else load_config()
    cams = load_calibration(cfg.calibration)
    gt = load_gt(cfg.ground_truth, cfg.gt_cache, list(cams))
    names = list(cams)
    frames = mtmc.eval_frames(DEV2026["frames"] if dev else VAL, step)
    classes = DEV2026["classes"] if dev else mtmc.DET_CLASS_IDS
    priors = None
    if dev:  # class priors re-fitted on the development scene (as in safety_dev.py)
        base, _, _ = mtmc.load_geometry_params(REPO / "results/geometry_val.json")
        priors = eg.fit_priors_on_train(cams, gt, (0, gt.num_frames), 90, base, max_range=PRIOR_FIT_RANGE)
    _STATE.update(
        cams=[cams[n] for n in names], names=names, gt=gt, frames=frames, step=step, cache={},
        classes=classes, priors=priors, dev=dev,
    )  # fmt: skip


def _clusters(assoc_over: dict):
    key = json.dumps(assoc_over, sort_keys=True)
    if key not in _STATE["cache"]:
        _STATE["cache"].clear()  # keep one association result in memory
        cfg = mtmc.make_config(REPO / "results/geometry_val.json", _STATE["step"], overrides=assoc_over)
        if _STATE["priors"] is not None:
            cfg.priors = _STATE["priors"]
        src = mtmc.gt_box_detections(_STATE["gt"], _STATE["names"], _STATE["frames"], classes=_STATE["classes"])
        _STATE["cache"][key] = mtmc.cluster_frames(_STATE["cams"], src, cfg)
    return _STATE["cache"][key]


def evaluate(overrides: dict) -> dict:
    t = time.time()
    assoc_over = {k: v for k, v in overrides.items() if k.startswith("assoc.")}
    cl = _clusters(assoc_over)
    cfg = mtmc.make_config(REPO / "results/geometry_val.json", _STATE["step"], overrides=overrides)
    out = mtmc.track_clusters(cl, cfg.tracker)
    res = mtmc.evaluate_tracking(_STATE["gt"], out, classes=_STATE["classes"])
    keep = ("HOTA", "DetA", "AssA", "LocA", "IDF1", "MOTA", "IDSW", "CLR_FP", "CLR_FN", "num_gt_ids", "num_pr_ids")
    score = 0.5 * (res["Person"]["HOTA"] + res["Forklift"]["HOTA"]) if _STATE["dev"] else res["all"]["HOTA"]
    return {
        "overrides": overrides,
        "HOTA": score,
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
    ap.add_argument("--scene", choices=["w015", "dev2026"], default="w015")
    ap.add_argument("--base", default=None, help="start from the best of this tuning output (not its runs)")
    ap.add_argument("--only", default=None, help="comma-separated grid keys to tune (others fixed)")
    args = ap.parse_args()
    dev = args.scene == "dev2026"
    agrid, tgrid = (DEV_ASSOC_GRID, DEV_TRACKER_GRID) if dev else (ASSOC_GRID, TRACKER_GRID)
    if args.only:
        keys = args.only.split(",")
        agrid = {k: v for k, v in agrid.items() if k in keys}
        tgrid = {k: v for k, v in tgrid.items() if k in keys}
    log: list = []
    start: dict = {}
    if args.init:
        prev = json.loads(Path(args.init).read_text())
        start, log = dict(prev["best"]), list(prev["runs"])
    elif args.base:
        start = dict(json.loads(Path(args.base).read_text())["best"])
    # association grid: one worker per association candidate (cluster cache per process)
    with ProcessPoolExecutor(max_workers=2, initializer=_init, initargs=(args.step, args.scene)) as pool:
        best = descend(pool, start, agrid, args.rounds, log)
    # tracker grid: clusters of the best association are cached per worker
    with ProcessPoolExecutor(max_workers=2, initializer=_init, initargs=(args.step, args.scene)) as pool:
        best = descend(pool, best, tgrid, args.rounds, log)
        final = pool.submit(evaluate, best).result()
    if dev:
        data = (
            "2026_Warehouse_020 (development scene) frames 0-2999, Person + Forklift, GT 2D boxes as detections "
            "(upper bound), all 16 cameras; class priors re-fitted on this scene"
        )
        objective = DEV2026["objective"]
    else:
        data = "Warehouse_015 val segment (frames 4500-5399), GT 2D boxes as detections (upper bound), all cameras"
        objective = "class-agnostic BEV HOTA, 1 m"
    out = {
        "data": data,
        "start": start,
        "step": args.step,
        "objective": objective,
        "grids": {"assoc": agrid, "tracker": tgrid},
        "best": best,
        "best_result": final,
        "runs": log,
    }
    if not dev:
        out["note"] = (
            "grids were extended at their edges (gate_chi2 20/30, max_dist[0] 4, min_height_ratio 0.95, "
            "n_init 8/12) after the first descent; the second descent started from the first best (--init)"
        )
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("best", best, "HOTA", final["HOTA"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
