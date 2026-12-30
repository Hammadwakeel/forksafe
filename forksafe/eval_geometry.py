"""Geometry validation against the 3D ground truth.

1. Projection: GT 3D boxes projected into every camera vs the GT 2D visible boxes (pixels).
2. Single-view lifting: GT 2D boxes lifted to the floor vs the GT 3D centre (metres), per class and method.
3. Multi-view: per-object fusion of all cameras' lifted estimates vs the GT 3D centre (metres).

The GT 2D boxes are *visible-part* boxes, so occluded feet etc. are included: these numbers are the
localisation error a perfect detector would get, not an idealised geometry error.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

from .calibration import Camera
from .gt import CLASSES, GroundTruth, box_corners
from .lifting import DEFAULT_FUSION, ClassPrior, FusionParams, fit_radius, fuse_views, lift_boxes, truncation_flags


def _stats(e: np.ndarray) -> Dict[str, float]:
    e = np.asarray(e, dtype=np.float64)
    if e.size == 0:
        return {"n": 0}
    return {
        "n": int(e.size),
        "mean": float(e.mean()),
        "p50": float(np.percentile(e, 50)),
        "p90": float(np.percentile(e, 90)),
        "p95": float(np.percentile(e, 95)),
    }


def _frame_mask(gt: GroundTruth, frames: Tuple[int, int], step: int) -> np.ndarray:
    f = gt.box_frame
    return (f >= frames[0]) & (f < frames[1]) & ((f - frames[0]) % step == 0)


def projection_errors(
    cams: Mapping[str, Camera], gt: GroundTruth, frames: Tuple[int, int], step: int = 10, min_height: float = 40.0
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Projected-3D-box vs GT-2D-box errors per class for boxes not touching the image border."""
    m = _frame_mask(gt, frames, step)
    out: Dict[str, Dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for ci, cid in enumerate(gt.cameras):
        cam = cams[cid]
        sel = np.where(m & (gt.box_cam == ci))[0]
        if not len(sel):
            continue
        obj = gt.box_obj[sel]
        box = gt.box_xyxy[sel].astype(np.float64)
        trunc = np.any(np.stack(truncation_flags(box, cam.width, cam.height)), axis=0)
        keep = (~trunc) & ((box[:, 3] - box[:, 1]) >= min_height)
        obj, box = obj[keep], box[keep]
        C = box_corners(gt.loc[obj], gt.scale[obj], gt.rot[obj, 2])  # (n, 8, 3)
        uv, depth = cam.project(C.reshape(-1, 3))
        uv = uv.reshape(-1, 8, 2)
        ok = (depth.reshape(-1, 8) > 0).all(axis=1)
        pb = np.c_[uv[..., 0].min(1), uv[..., 1].min(1), uv[..., 0].max(1), uv[..., 1].max(1)][ok]
        box, cls = box[ok], gt.cls[obj[ok]]
        ix = np.clip(np.minimum(pb[:, 2], box[:, 2]) - np.maximum(pb[:, 0], box[:, 0]), 0, None)
        iy = np.clip(np.minimum(pb[:, 3], box[:, 3]) - np.maximum(pb[:, 1], box[:, 1]), 0, None)
        inter = ix * iy
        area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])  # noqa: E731
        iou = inter / (area(pb) + area(box) - inter)
        # floor contact point of the GT centre vs box bottom-centre (persons: feet)
        foot = gt.loc[obj[ok]].copy()
        foot[:, 2] = 0.0
        fuv, _ = cam.project(foot)
        for c in np.unique(cls):
            k = cls == c
            name = CLASSES[c]
            out[name]["iou"].extend(iou[k])
            out[name]["bottom_px"].extend(np.abs(pb[k, 3] - box[k, 3]))
            out[name]["top_px"].extend(np.abs(pb[k, 1] - box[k, 1]))
            out[name]["center_u_px"].extend(np.abs(0.5 * (pb[k, 0] + pb[k, 2]) - 0.5 * (box[k, 0] + box[k, 2])))
            out[name]["foot_u_px"].extend(np.abs(fuv[k, 0] - 0.5 * (box[k, 0] + box[k, 2])))
            out[name]["foot_v_px"].extend(np.abs(fuv[k, 1] - box[k, 3]))
    return {c: {k: _stats(np.asarray(v)) for k, v in d.items()} for c, d in out.items()}


def lift_all(
    cams: Mapping[str, Camera],
    gt: GroundTruth,
    frames: Tuple[int, int],
    step: int,
    method: str,
    priors: Optional[Mapping[int, ClassPrior]] = None,
    px_sigma_frac: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """Lift every GT 2D box in the frame range. Returns arrays aligned per box."""
    m = _frame_mask(gt, frames, step)
    parts: Dict[str, List[np.ndarray]] = defaultdict(list)
    for ci, cid in enumerate(gt.cameras):
        cam = cams[cid]
        sel = np.where(m & (gt.box_cam == ci))[0]
        if not len(sel):
            continue
        obj = gt.box_obj[sel]
        box = gt.box_xyxy[sel].astype(np.float64)
        kw = {} if px_sigma_frac is None else {"px_sigma_frac": px_sigma_frac}
        xy, cov = lift_boxes(cam, box, gt.cls[obj], method=method, priors=priors, **kw)
        parts["obj"].append(obj)
        parts["cam"].append(np.full(len(sel), ci))
        parts["xy"].append(xy)
        parts["cov"].append(cov)
        parts["cam_xy"].append(np.repeat(cam.ground_xy()[None], len(sel), axis=0))
        parts["bottom_cut"].append(truncation_flags(box, cam.width, cam.height)[3])
    res = {k: np.concatenate(v) for k, v in parts.items()}
    res["err"] = np.linalg.norm(res["xy"] - gt.loc[res["obj"], :2], axis=1)
    res["cls"] = gt.cls[res["obj"]]
    return res


def fit_priors_on_train(
    cams: Mapping[str, Camera],
    gt: GroundTruth,
    train: Tuple[int, int],
    step: int,
    base: Mapping[int, ClassPrior],
    max_range: Optional[float] = None,
) -> Dict[int, ClassPrior]:
    """Height = mean GT box height, radius = median along-ray offset of bottom-only estimates (training only).

    ``max_range`` (m): fit the radius only on views whose bottom-centre lift is within this distance of the
    camera (on large scenes far, grazing and occluded views otherwise dominate the median).
    """
    rows = (gt.frame >= train[0]) & (gt.frame < train[1])
    lifted = lift_all(cams, gt, train, step, "homography")
    if max_range is not None:
        near = np.linalg.norm(lifted["xy"] - lifted["cam_xy"], axis=1) <= max_range
        lifted = {k: v[near] for k, v in lifted.items()}
    out: Dict[int, ClassPrior] = {}
    for c in range(len(CLASSES)):
        p = base[c]
        mr = rows & (gt.cls == c)
        h = float(gt.scale[mr, 2].mean()) if mr.any() else p.height
        k = (lifted["cls"] == c) & ~lifted["bottom_cut"]
        r = fit_radius(gt.loc[lifted["obj"][k], :2], lifted["xy"][k], lifted["cam_xy"][k]) if p.use_top else 0.0
        out[c] = ClassPrior(height=h, radius=max(0.0, r if r is not None else p.radius), use_top=p.use_top)
    return out


def lifting_errors(lifted: Mapping[str, np.ndarray]) -> Dict[str, Dict[str, Dict[str, float]]]:
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for c in np.unique(lifted["cls"]):
        k = lifted["cls"] == c
        out[CLASSES[c]] = {
            "all": _stats(lifted["err"][k]),
            "bottom_visible": _stats(lifted["err"][k & ~lifted["bottom_cut"]]),
        }
    return out


def multiview_errors(
    gt: GroundTruth,
    lifted: Mapping[str, np.ndarray],
    min_views: int = 2,
    fusion: Optional[Mapping[int, FusionParams]] = None,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Fuse all views of each object row; compare to mean of single views and the best single view."""
    order = np.argsort(lifted["obj"], kind="stable")
    obj = lifted["obj"][order]
    starts = np.flatnonzero(np.r_[True, obj[1:] != obj[:-1]])
    ends = np.r_[starts[1:], len(obj)]
    errs: Dict[int, Dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for s, e in zip(starts, ends):
        idx = order[s:e]
        if len(idx) < min_views:
            continue
        o = obj[s]
        g = gt.loc[o, :2]
        c = int(gt.cls[o])
        fp = (fusion or DEFAULT_FUSION)[c]
        x, _ = fuse_views(lifted["xy"][idx], lifted["cov"][idx], model_sigma=fp.model_sigma, huber_k=fp.huber_k)
        errs[c]["fused"].append(np.linalg.norm(x - g))
        errs[c]["single_view_mean"].append(float(np.mean(lifted["err"][idx])))
        errs[c]["naive_average"].append(np.linalg.norm(lifted["xy"][idx].mean(axis=0) - g))
    return {CLASSES[c]: {k: _stats(np.asarray(v)) for k, v in d.items()} for c, d in errs.items()}


def select_fusion_params(
    cams: Mapping[str, Camera],
    gt: GroundTruth,
    train: Tuple[int, int],
    priors: Mapping[int, ClassPrior],
    step: int = 60,
    px_fracs: Tuple[float, ...] = (0.02, 0.05, 0.1),
    model_sigmas: Tuple[float, ...] = (0.05, 0.15, 0.3, 0.6),
    huber_ks: Tuple[float, ...] = (1.0, 2.0, 4.0),
) -> Tuple[float, Dict[int, FusionParams], List[dict]]:
    """Grid search (training frames only): one global pixel-noise fraction, per-class fusion params.

    Criterion: mean fused error summed over classes for the pixel fraction, per-class mean for the rest.
    """
    rows: List[dict] = []
    best_total, best = np.inf, (px_fracs[0], dict(DEFAULT_FUSION))
    for pf in px_fracs:
        lifted = lift_all(cams, gt, train, step, "height_prior", priors, px_sigma_frac=pf)
        per_class: Dict[int, Tuple[float, FusionParams]] = {}
        for ms in model_sigmas:
            for hk in huber_ks:
                fp = FusionParams(ms, hk)
                mv = multiview_errors(gt, lifted, fusion={c: fp for c in range(len(CLASSES))})
                for name, d in mv.items():
                    c = CLASSES.index(name)
                    e = d["fused"]["mean"]
                    rows.append({"px_sigma_frac": pf, "model_sigma": ms, "huber_k": hk, "class": name, "mean": e})
                    if c not in per_class or e < per_class[c][0]:
                        per_class[c] = (e, fp)
        total = sum(v[0] for v in per_class.values())
        if total < best_total:
            best_total = total
            best = (pf, {c: per_class[c][1] if c in per_class else DEFAULT_FUSION[c] for c in DEFAULT_FUSION})
    return best[0], best[1], rows
