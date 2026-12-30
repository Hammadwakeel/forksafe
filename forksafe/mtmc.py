"""Multi-camera BEV tracking runner: detections -> lifting -> association -> tracker -> BEV metrics.

``gt_box_detections`` turns the ground-truth 2D boxes into detections (score 1). Tracking on them is an
*upper bound* of the pipeline (perfect detector, real lifting/association/tracking), not a system result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .association import AssocParams, Detections, associate_frame, lift_frame
from .calibration import Camera
from .gt import CLASSES, GroundTruth
from .lifting import ClassPrior, FusionParams
from .metrics.bev import Sequence2D, evaluate
from .tracker import BEVTracker, TrackerParams

DET_CLASS_IDS = (0, 1, 2, 3)


def eval_frames(frames: Tuple[int, int], step: int) -> np.ndarray:
    return np.arange(frames[0], frames[1], step)


def gt_box_detections(
    gt: GroundTruth,
    cameras: Sequence[str],
    frames: np.ndarray,
    classes: Sequence[int] = DET_CLASS_IDS,
    min_h: float = 10.0,
    min_w: float = 4.0,
) -> Iterator[Tuple[int, List[Optional[Detections]]]]:
    """Per frame: list (aligned with ``cameras``) of GT boxes as detections with score 1."""
    cam_idx = np.array([gt.cam_index[c] for c in cameras])
    m = np.isin(gt.box_frame, frames) & np.isin(gt.box_cam, cam_idx) & np.isin(gt.cls[gt.box_obj], list(classes))
    xyxy = gt.box_xyxy.astype(np.float64)
    m &= ((xyxy[:, 3] - xyxy[:, 1]) >= min_h) & ((xyxy[:, 2] - xyxy[:, 0]) >= min_w)
    sel = np.flatnonzero(m)
    sel = sel[np.lexsort((gt.box_cam[sel], gt.box_frame[sel]))]
    bf = gt.box_frame[sel]
    pos = {c: i for i, c in enumerate(cam_idx.tolist())}
    for f in frames.tolist():
        lo, hi = np.searchsorted(bf, f), np.searchsorted(bf, f, side="right")
        rows = sel[lo:hi]
        out: List[Optional[Detections]] = [None] * len(cameras)
        for c in np.unique(gt.box_cam[rows]).tolist():
            r = rows[gt.box_cam[rows] == c]
            out[pos[c]] = Detections(xyxy=xyxy[r], cls=gt.cls[gt.box_obj[r]].astype(np.int64), score=np.ones(len(r)))
        yield f, out


@dataclass
class PipelineConfig:
    assoc: AssocParams = field(default_factory=AssocParams)
    tracker: TrackerParams = field(default_factory=TrackerParams)
    priors: Optional[Mapping[int, ClassPrior]] = None
    fusion: Optional[Mapping[int, FusionParams]] = None
    px_sigma_frac: Optional[float] = None
    method: str = "height_prior"


@dataclass
class TrackingOutput:
    frames: np.ndarray
    ids: List[np.ndarray]
    cls: List[np.ndarray]
    xy: List[np.ndarray]
    n_clusters: List[int] = field(default_factory=list)


def run_tracking(
    cams: Sequence[Camera], source: Iterator[Tuple[int, List[Optional[Detections]]]], cfg: PipelineConfig
) -> TrackingOutput:
    trk = BEVTracker(cfg.tracker)
    out = TrackingOutput(np.zeros(0, int), [], [], [])
    frames = []
    for f, dets in source:
        fr = lift_frame(cams, dets, cfg.priors, cfg.method, cfg.px_sigma_frac, cfg.assoc)
        clusters = associate_frame(fr, cfg.assoc, cfg.fusion)
        if clusters:
            xy = np.array([c.xy for c in clusters])
            cov = np.array([c.cov for c in clusters])
            cl = np.array([c.cls for c in clusters])
            sc = np.array([c.score for c in clusters])
        else:
            xy, cov, cl, sc = np.zeros((0, 2)), np.zeros((0, 2, 2)), np.zeros(0, int), np.zeros(0)
        ids, tc, txy = trk.step(xy, cov, cl, sc)
        frames.append(f)
        out.ids.append(ids)
        out.cls.append(tc)
        out.xy.append(txy)
        out.n_clusters.append(len(clusters))
    out.frames = np.array(frames)
    return out


def gt_sequence_parts(gt: GroundTruth, frames: np.ndarray, classes: Sequence[int]):
    ids, cls, xy = [], [], []
    for f in frames.tolist():
        r = gt.rows(f)
        m = np.isin(gt.cls[r], list(classes))
        ids.append(gt.oid[r][m].astype(np.int64))
        cls.append(gt.cls[r][m].astype(np.int64))
        xy.append(gt.loc[r][m, :2])
    return ids, cls, xy


def evaluate_tracking(
    gt: GroundTruth, out: TrackingOutput, classes: Sequence[int] = DET_CLASS_IDS, per_class: bool = True
) -> Dict[str, Dict[str, float]]:
    """BEV HOTA/IDF1/CLEAR (1 m) class-agnostic over ``classes`` and per class (GT class vs track class)."""
    gids, gcls, gxy = gt_sequence_parts(gt, out.frames, classes)
    res: Dict[str, Dict[str, float]] = {}
    groups: Dict[str, Tuple[int, ...]] = {"all": tuple(classes)}
    if per_class:
        groups.update({CLASSES[c]: (c,) for c in classes})
    for name, cs in groups.items():
        cs_l = list(cs)
        seq = Sequence2D(
            gt_ids=[i[np.isin(c, cs_l)] for i, c in zip(gids, gcls)],
            gt_xy=[x[np.isin(c, cs_l)] for x, c in zip(gxy, gcls)],
            pr_ids=[i[np.isin(c, cs_l)] for i, c in zip(out.ids, out.cls)],
            pr_xy=[x[np.isin(c, cs_l)] for x, c in zip(out.xy, out.cls)],
        )
        if sum(len(g) for g in seq.gt_ids) == 0:
            continue
        r = evaluate(seq)
        r["num_gt_ids"] = int(len(np.unique(np.concatenate(seq.gt_ids))))
        r["num_pr_ids"] = int(len(np.unique(np.concatenate(seq.pr_ids)))) if any(len(p) for p in seq.pr_ids) else 0
        res[name] = r
    return res
