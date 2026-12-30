#!/usr/bin/env python3
"""Detector annotations (and optionally frames) for a cross-scene test: every ``--step``-th frame of the whole
recording, all cameras of the scene, same box filters and categories as the Warehouse_015 detector data.

Protocol fixed before any evaluation on these scenes: 2025 Warehouse_006 (primary, all 4 classes) and
2025 Warehouse_016 (person-only check), every 30th frame, all cameras, frames 0-8999. Test only.

Usage (PC, labels):   python scripts/detector/prep_crossscene.py --dataset <scene dir> --out data/det_<scene>
       (Jetson, frames): python3 -m ... --frames-only (inside the container, videos under <scene dir>/videos)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from forksafe.calibration import load_calibration  # noqa: E402
from forksafe.config import load_config  # noqa: E402
from forksafe.dataprep import build_coco, extract_frames, frames_needed  # noqa: E402
from forksafe.gt import load_gt  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=int, default=30)
    ap.add_argument("--frames-only", action="store_true")
    ap.add_argument("--labels-only", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    cfg = load_config(dataset_root=args.dataset)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scene = cfg.dataset_root.name.lower()
    ann = out / f"{scene}.json"
    cams = load_calibration(cfg.calibration)
    if not args.frames_only:
        gt = load_gt(cfg.ground_truth, cfg.gt_cache, list(cams))
        coco = build_coco(gt, (0, gt.num_frames), args.step, list(cams))
        coco["info"] = {"scene": cfg.dataset_root.name, "step": args.step, "frames": [0, gt.num_frames]}
        ann.write_text(json.dumps(coco))
        n = {c["name"]: sum(1 for a in coco["annotations"] if a["category_id"] == c["id"] and not a.get("iscrowd"))
             for c in coco["categories"]}  # fmt: skip
        print(f"{ann}: {len(coco['images'])} images, boxes {n}")
    if args.labels_only:
        return 0
    need = frames_needed([ann])
    res = extract_frames({c: cfg.video(c) for c in cams}, need, out / "images", 95, args.workers)
    for cam, written, total in res:
        print(f"{cam}: wrote {written} of {total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
