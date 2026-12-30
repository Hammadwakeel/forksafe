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


def file_detections(
    path,
    cameras: Sequence[str],
    frames: np.ndarray,
    min_score: float = 0.1,
    classes: Sequence[int] = DET_CLASS_IDS,
) -> Iterator[Tuple[int, List[Optional[Detections]]]]:
    """Per frame: detector output saved by ``scripts/detector/detect_video.py`` (aligned with ``cameras``)."""
    z = np.load(path)
    names = [str(c) for c in z["cameras"]]
    cam_of = np.array([cameras.index(n) if n in cameras else -1 for n in names])[z["camera"]]
    m = (z["score"] >= min_score) & np.isin(z["label"], list(classes)) & (cam_of >= 0) & np.isin(z["frame"], frames)
    fr, cam, lab, sc, box = z["frame"][m], cam_of[m], z["label"][m], z["score"][m], z["xyxy"][m].astype(np.float64)
    order = np.lexsort((cam, fr))
    fr, cam, lab, sc, box = fr[order], cam[order], lab[order], sc[order], box[order]
    for f in frames.tolist():
        lo, hi = np.searchsorted(fr, f), np.searchsorted(fr, f, side="right")
        out: List[Optional[Detections]] = [None] * len(cameras)
        for c in np.unique(cam[lo:hi]).tolist():
            r = np.arange(lo, hi)[cam[lo:hi] == c]
            out[c] = Detections(xyxy=box[r], cls=lab[r].astype(np.int64), score=sc[r].astype(np.float64))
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


@dataclass
class FrameClusters:
    frame: int
    xy: np.ndarray  # (K, 2)
    cov: np.ndarray  # (K, 2, 2)
    cls: np.ndarray  # (K,)
    score: np.ndarray  # (K,)
    n_views: np.ndarray  # (K,)


def cluster_frames(
    cams: Sequence[Camera], source: Iterator[Tuple[int, List[Optional[Detections]]]], cfg: PipelineConfig
) -> List[FrameClusters]:
    """Lifting + per-frame cross-camera association for every frame of ``source``."""
    out: List[FrameClusters] = []
    for f, dets in source:
        fr = lift_frame(cams, dets, cfg.priors, cfg.method, cfg.px_sigma_frac, cfg.assoc)
        cl = associate_frame(fr, cfg.assoc, cfg.fusion)
        if cl:
            out.append(
                FrameClusters(
                    f,
                    np.array([c.xy for c in cl]),
                    np.array([c.cov for c in cl]),
                    np.array([c.cls for c in cl]),
                    np.array([c.score for c in cl]),
                    np.array([len(c.members) for c in cl]),
                )
            )
        else:
            z = np.zeros(0, int)
            out.append(FrameClusters(f, np.zeros((0, 2)), np.zeros((0, 2, 2)), z, np.zeros(0), z))
    return out


def track_clusters(clusters: Sequence[FrameClusters], params: TrackerParams) -> TrackingOutput:
    trk = BEVTracker(params)
    out = TrackingOutput(np.array([c.frame for c in clusters]), [], [], [])
    for c in clusters:
        ids, tc, txy = trk.step(c.xy, c.cov, c.cls, c.score)
        out.ids.append(ids)
        out.cls.append(tc)
        out.xy.append(txy)
        out.n_clusters.append(len(c.xy))
    return out


def run_tracking(
    cams: Sequence[Camera], source: Iterator[Tuple[int, List[Optional[Detections]]]], cfg: PipelineConfig
) -> TrackingOutput:
    return track_clusters(cluster_frames(cams, source, cfg), cfg.tracker)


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


def load_geometry_params(path) -> Tuple[Dict[int, ClassPrior], Dict[int, FusionParams], float]:
    """Priors / fusion parameters / pixel noise fitted on the training segment (``forksafe geometry``)."""
    import json

    with open(path, encoding="utf-8") as f:
        g = json.load(f)
    from .lifting import DEFAULT_FUSION, DEFAULT_PRIORS

    priors = {**DEFAULT_PRIORS, **{int(k): ClassPrior(**v) for k, v in g["priors"].items()}}
    fusion = {**DEFAULT_FUSION, **{int(k): FusionParams(**v) for k, v in g["fusion"].items()}}
    return priors, fusion, float(g["px_sigma_frac"])


def _replace_nested(obj, overrides: Mapping[str, object]):
    import dataclasses

    plain = {}
    for k, v in overrides.items():
        if "[" in k:  # e.g. "max_dist[0]": per-class mapping entry (ray_sigma[1] etc.)
            name, key = k[:-1].split("[")
            d = dict(plain.get(name, getattr(obj, name)))
            d[int(key)] = v
            plain[name] = d
        elif isinstance(v, Mapping):  # per-class mapping given whole (JSON keys are strings)
            plain[k] = {int(kk): vv for kk, vv in v.items()}
        else:
            plain[k] = v
    return dataclasses.replace(obj, **plain)


def make_config(
    geometry_json, step: int, fps: float = 30.0, overrides: Optional[Mapping[str, object]] = None
) -> PipelineConfig:
    """Pipeline config from the training-fitted geometry and ``{"assoc.x": .., "tracker.y": ..}`` overrides."""
    priors, fusion, pxf = load_geometry_params(geometry_json)
    overrides = dict(overrides or {})
    a = {k.split(".", 1)[1]: v for k, v in overrides.items() if k.startswith("assoc.")}
    t = {k.split(".", 1)[1]: v for k, v in overrides.items() if k.startswith("tracker.")}
    t.setdefault("dt", step / fps)
    return PipelineConfig(
        assoc=_replace_nested(AssocParams(), a),
        tracker=_replace_nested(TrackerParams(), t),
        priors=priors,
        fusion=fusion,
        px_sigma_frac=pxf,
    )
