#!/usr/bin/env python3
"""Hand-picked association candidates on the 2026 development scene (frames 0-2999, GT boxes, upper bound).

After the coordinate descent (results/tracking_tuning_gtbox_dev2026_radius0.json, run with the forklift footprint
radius fitted as 0 on all views) the radius was re-fitted on views within 20 m (0.73 m) and four structural
variants were compared: dropping far forklift views vs keeping far views as unreliable (bearing-dominant) views,
then triangulation-angle variants. Selection: maximum objective.
Objective as in tune_bev.py --scene dev2026. Output: results/tracking_dev2026_candidates.json.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/tracking"))
import tune_bev as tb  # noqa: E402

if __name__ == "__main__":
    base = json.loads((REPO / "results/tracking_tuning_gtbox_dev2026_radius0.json").read_text())["best"]
    base = {k: v for k, v in base.items() if not k.startswith("assoc.max_range")}
    cands = [
        {**base, "assoc.max_range[1]": 30.0},
        {**base, "assoc.reliable_range[0]": 40.0, "assoc.reliable_range[1]": 30.0},
        {**base, "assoc.reliable_range[0]": 40.0, "assoc.reliable_range[1]": 20.0},
        {**base, "assoc.reliable_range[1]": 20.0, "assoc.unreliable_ray_sigma": 5.0},
    ]
    # second batch: clusters of unreliable (far) views count as reliable when their rays cross at >= the angle
    d = cands[3]
    cands += [
        {**d, "assoc.triangulation_min_angle": 20.0},
        {**d, "assoc.triangulation_min_angle": 40.0},
        {**d, "assoc.triangulation_min_angle": 20.0, "assoc.reliable_range[0]": 40.0},
        {
            **d,
            "assoc.triangulation_min_angle": 20.0,
            "assoc.reliable_range[1]": 15.0,
            "assoc.unreliable_ray_sigma": 10.0,
        },
    ]
    with ProcessPoolExecutor(max_workers=2, initializer=tb._init, initargs=(3, "dev2026")) as pool:
        res = list(pool.map(tb.evaluate, cands))
    for r in res:
        m = r["metrics"]
        print(r["overrides"], f"obj {r['HOTA']:.3f}", {k: round(m[k]["HOTA"], 3) for k in ("Person", "Forklift")})
    best = max(res, key=lambda r: r["HOTA"])
    out = {
        "data": "2026_Warehouse_020 frames 0-2999, every 3rd, GT boxes (upper bound)",
        "candidates": res,
        "best": best["overrides"],
    }
    (REPO / "results/tracking_dev2026_candidates.json").write_text(json.dumps(out, indent=2))
