"""Command line interface: ``forksafe <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, List, Optional

from .config import Config, load_config

log = logging.getLogger("forksafe")


def _dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=float)
    log.info("wrote %s", path)


def _load(cfg: Config):
    from .calibration import load_calibration
    from .gt import load_gt

    cams = load_calibration(cfg.calibration)
    gt = load_gt(cfg.ground_truth, cfg.gt_cache, list(cams))
    return cams, gt


def cmd_gt_index(cfg: Config, args: argparse.Namespace) -> int:
    from .calibration import load_calibration
    from .gt import build_gt_cache

    t = time.time()
    build_gt_cache(cfg.ground_truth, cfg.gt_cache, list(load_calibration(cfg.calibration)))
    log.info("GT index %s built in %.1f s", cfg.gt_cache, time.time() - t)
    return 0


def cmd_geometry(cfg: Config, args: argparse.Namespace) -> int:
    from . import eval_geometry as eg
    from .lifting import DEFAULT_PRIORS
    from .splits import SPLITS

    if args.split == "test" and not args.allow_test:
        log.error("the test segment is used once per reported configuration; pass --allow-test deliberately")
        return 2
    cams, gt = _load(cfg)
    train = SPLITS["train"]
    priors = eg.fit_priors_on_train(cams, gt, train, args.fit_step, DEFAULT_PRIORS)
    px_frac, fusion, grid = eg.select_fusion_params(cams, gt, train, priors, step=args.grid_step)
    rng = SPLITS[args.split]
    out: dict = {
        "split": args.split,
        "frames": list(rng),
        "step": args.step,
        "fitted_on": {"frames": list(train), "priors_step": args.fit_step, "grid_step": args.grid_step},
        "priors": {k: vars(v) for k, v in priors.items()},
        "px_sigma_frac": px_frac,
        "fusion": {k: vars(v) for k, v in fusion.items()},
        "projection": eg.projection_errors(cams, gt, rng, step=args.step),
        "single_view": {},
        "multi_view": {},
    }
    for method in ("homography", "height_prior"):
        lifted = eg.lift_all(cams, gt, rng, args.step, method, priors, px_sigma_frac=px_frac)
        out["single_view"][method] = eg.lifting_errors(lifted)
        out["multi_view"][method] = eg.multiview_errors(gt, lifted, fusion=fusion)
    _dump(out, cfg.results_dir / f"geometry_{args.split}.json")
    _dump(grid, cfg.results_dir / "geometry_fusion_grid_train.json")
    _print_geometry(out)
    return 0


def _print_geometry(out: dict) -> None:
    print(f"\nProjection (GT 3D box -> image vs GT 2D box, untruncated, h>=40 px), split={out['split']}")
    for c, d in out["projection"].items():
        print(
            f"  {c:12s} n={d['iou']['n']:6d}  top |dv| p50 {d['top_px']['p50']:.1f} px  "
            f"foot |du| p50 {d['foot_u_px']['p50']:.1f} px  foot |dv| p50 {d['foot_v_px']['p50']:.1f} px  "
            f"IoU p50 {d['iou']['p50']:.3f}"
        )
    for method in ("homography", "height_prior"):
        print(f"\nSingle-view lifting ({method}), floor error vs GT centre (m): p50 / p90 / mean")
        for c, d in out["single_view"][method].items():
            a = d["all"]
            print(f"  {c:12s} n={a['n']:6d}  {a['p50']:.3f} / {a['p90']:.3f} / {a['mean']:.3f}")
        print(f"Multi-view (>=2 cams) from {method}: fused vs naive average vs single-view mean (p50 m)")
        for c, d in out["multi_view"][method].items():
            print(
                f"  {c:12s} n={d['fused']['n']:6d}  fused {d['fused']['p50']:.3f} (p90 {d['fused']['p90']:.3f})"
                f"  avg {d['naive_average']['p50']:.3f}  single {d['single_view_mean']['p50']:.3f}"
            )


def cmd_gt_events(cfg: Config, args: argparse.Namespace) -> int:
    from .safety import SafetyRule, gt_conflict_events
    from .splits import SPLITS

    _, gt = _load(cfg)
    s = cfg.raw.get("safety", {})
    rule = SafetyRule(
        d_alert=s.get("d_alert", 3.0),
        v_min=s.get("v_min", 0.3),
        ttc_max=s.get("ttc_max", 2.0),
        vel_window_s=s.get("vel_window_s", 0.5),
    )
    vehicles = args.vehicles or s.get("vehicle_classes", ["Forklift"])
    res: dict = {"rule": vars(rule), "vehicle_classes": vehicles, "splits": {}}
    for name, rng in SPLITS.items():
        events, stats = gt_conflict_events(gt, rule, vehicles, rng)
        res["splits"][name] = {"stats": stats, "events": [e.as_dict() for e in events]}
        print(f"{name:5s} {rng}: {stats}")
    tag = "-".join(v.lower() for v in vehicles)
    _dump(res, cfg.results_dir / f"gt_events_{tag}.json")
    return 0


def cmd_prep_det(cfg: Config, args: argparse.Namespace) -> int:
    from .dataprep import build_coco_sets, extract_frames, frames_needed
    from .splits import ALL_CAMERAS

    d = cfg.raw.get("detector_data", {})
    out = Path(args.out or d.get("out_dir", "data/det"))
    out = out if out.is_absolute() else cfg.results_dir.parent / out
    if not args.frames_only:
        _, gt = _load(cfg)
        steps = d.get("step", {"train": 10, "val": 10, "test": 10})
        summary = build_coco_sets(gt, out, steps, d.get("min_box_height", 10), d.get("min_box_width", 4))
        print(json.dumps(summary, indent=2))
    if args.labels_only:
        return 0
    sets = [out / f"{n}.json" for n in args.sets]
    need = frames_needed(sets)
    t = time.time()
    res = extract_frames(
        {c: cfg.video(c) for c in ALL_CAMERAS}, need, out / "images", d.get("jpeg_quality", 95), args.workers
    )
    for cam, written, total in res:
        log.info("%s: wrote %d (of %d needed)", cam, written, total)
    log.info("frames extracted in %.0f s", time.time() - t)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="forksafe", description=__doc__)
    p.add_argument("--config", default=None, help="YAML config (default configs/warehouse_015.yaml)")
    p.add_argument("--dataset", default=None, help="dataset root (overrides config and FORKSAFE_DATASET)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("gt-index", help="build the columnar GT index from ground_truth.json")

    g = sub.add_parser("geometry", help="projection / lifting / multi-view errors against the 3D GT")
    g.add_argument("--split", default="val", choices=["train", "val", "test"])
    g.add_argument("--allow-test", action="store_true")
    g.add_argument("--step", type=int, default=10, help="evaluate every n-th frame")
    g.add_argument("--fit-step", type=int, default=10)
    g.add_argument("--grid-step", type=int, default=60)

    e = sub.add_parser("gt-events", help="GT safety conflict events (design §3.5)")
    e.add_argument("--vehicles", nargs="+", default=None, help="vehicle classes (default: config, Forklift)")

    d = sub.add_parser("prep-det", help="detector data: COCO JSONs from GT, then frames from the videos")
    d.add_argument("--out", default=None)
    d.add_argument("--labels-only", action="store_true")
    d.add_argument("--frames-only", action="store_true")
    d.add_argument("--sets", nargs="+", default=["train", "val", "val_holdout"])
    d.add_argument("--workers", type=int, default=2)
    return p


COMMANDS = {
    "gt-index": cmd_gt_index,
    "geometry": cmd_geometry,
    "gt-events": cmd_gt_events,
    "prep-det": cmd_prep_det,
}


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    cfg = load_config(args.config, args.dataset)
    return COMMANDS[args.cmd](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
