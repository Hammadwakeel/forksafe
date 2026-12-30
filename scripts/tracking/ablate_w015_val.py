#!/usr/bin/env python3
"""Component ablation of the BEV tracker on Warehouse_015 val, GT boxes (upper bound): one component off at a time.

Starts from the tuned configuration (results/tracking_tuning_gtbox_val.json). Output:
results/tracking_ablation_gtbox_val.json. Usage: python scripts/tracking/ablate_w015_val.py
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/tracking"))
import tune_bev as tb  # noqa: E402

ABLATIONS = {
    "full": {},
    "no OCR": {"tracker.ocr": False},
    "no ORU": {"tracker.oru": False},
    "no OCR, no ORU": {"tracker.ocr": False, "tracker.oru": False},
    "single stage": {"tracker.two_stage": False},
    "no cluster merge": {"assoc.merge": False},
    "no occluded-foot check": {"assoc.foot_check": False},
}

if __name__ == "__main__":
    best = json.loads((REPO / "results/tracking_tuning_gtbox_val.json").read_text())["best"]
    cands = [{**best, **a} for a in ABLATIONS.values()]
    with ProcessPoolExecutor(max_workers=2, initializer=tb._init, initargs=(3, "w015")) as pool:
        res = list(pool.map(tb.evaluate, cands))
    out = {}
    for name, r in zip(ABLATIONS, res):
        m = r["metrics"]["all"]
        out[name] = r
        print(f"{name:24s} HOTA {m['HOTA']:.3f} AssA {m['AssA']:.3f} IDF1 {m['IDF1']:.3f} IDSW {int(m['IDSW'])}")
    (REPO / "results/tracking_ablation_gtbox_val.json").write_text(json.dumps(out, indent=2))
