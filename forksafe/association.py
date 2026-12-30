"""Cross-camera association per frame in bird's-eye view (design §3.4).

Every camera's detections are lifted to floor positions with a covariance (``lifting.lift_boxes``). Per class,
detections from different cameras that describe the same object are grouped into *clusters*:

1. cameras are visited in a fixed order; each camera's detections are matched one-to-one (Hungarian) to the
   clusters built so far, with cost = squared Mahalanobis distance of the floor positions under the summed
   covariances (detection covariance + lifting-model noise + cluster covariance);
2. a pair is admissible only if the cluster has no member from that camera yet (one detection per camera per
   object), the Mahalanobis distance passes the chi-square gate ``gate_chi2`` and the Euclidean distance is
   below the class radius ``max_dist``; unmatched detections start new clusters;
3. after all cameras, clusters with disjoint camera sets are merged greedily while their distance passes the
   same gates (removes the dependence on the camera order);
4. each cluster's position is the robust (Huber IRLS) information-weighted fusion of its members
   (``lifting.fuse_views``) and its score is the noisy-or of the member scores, 1 - prod(1 - s_i).

No appearance (ReID) term yet: the design's ReID cosine cost is a later component.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .calibration import Camera
from .lifting import DEFAULT_FUSION, DEFAULT_PRIORS, ClassPrior, FusionParams, fuse_views, lift_boxes, truncation_flags

BIG = 1e9


@dataclass(frozen=True)
class AssocParams:
    gate_chi2: float = 9.21  # chi-square 2 dof, 99 %
    max_dist: Mapping[int, float] = field(
        default_factory=lambda: {0: 1.5, 1: 3.0, 2: 2.0, 3: 1.5, 4: 1.5, 5: 2.5}
    )  # m, Euclidean gate per class
    merge: bool = True
    extra_sigma: float = 0.25  # m, isotropic noise added to every pair's covariance for gating only
    # Occluded-foot check for person-like classes (training-segment analysis, every 30th frame: views with
    # box height < 0.85 x the height a standing person of the prior height would have at the lifted foot point,
    # or with the box bottom on the image border, have median floor error 1.4-6.7 m vs 0.16 m otherwise).
    min_height_ratio: float = 0.85
    foot_check: bool = True  # False = ablation: every view reliable
    unreliable_ray_sigma: float = 2.0  # m, std added along the camera ray to unreliable views
    unreliable_max_dist: float = 6.0  # m, Euclidean gate for an unreliable view
    unreliable_score: float = 0.3  # cluster score factor when no member view is reliable
    person_like: Tuple[int, ...] = (0, 4)
    # Std (m) added along the camera ray to *every* view of a class (bearing-dominant fusion), e.g. for scenes
    # with low, near-horizontal cameras where the floor range of a box is unreliable. Empty = off.
    ray_sigma: Mapping[int, float] = field(default_factory=dict)
    # Views are dropped when the lifted point is farther than max_range[class] (m) from the camera's floor point
    # or the box is lower than min_box_h px (far, grazing views dominate the error on large scenes). Empty = off.
    max_range: Mapping[int, float] = field(default_factory=dict)
    min_box_h: float = 0.0
    # Views lifted farther than reliable_range[class] (m) are kept but treated like occluded-foot views
    # (along-ray covariance inflation, low cluster score when no member is reliable). Empty = off.
    reliable_range: Mapping[int, float] = field(default_factory=dict)
    # A cluster of unreliable views only counts as reliable when >= 2 of its camera rays cross at an angle of at
    # least this many degrees (range from triangulation instead of the foot point). 0 = off.
    triangulation_min_angle: float = 0.0


@dataclass
class Detections:
    """Detections of one camera in one frame."""

    xyxy: np.ndarray  # (N, 4) pixels
    cls: np.ndarray  # (N,) int class ids
    score: np.ndarray  # (N,) in [0, 1]


@dataclass
class Cluster:
    xy: np.ndarray  # (2,) fused floor position
    cov: np.ndarray  # (2, 2)
    cls: int
    score: float
    reliable: bool
    members: List[Tuple[int, int]]  # (camera index, detection index)
    views_xy: np.ndarray  # (K, 2) single-view positions
    views_cov: np.ndarray  # (K, 2, 2)
    views_score: np.ndarray  # (K,)

    @property
    def cams(self) -> set:
        return {m[0] for m in self.members}


@dataclass
class LiftedFrame:
    cam: np.ndarray  # (M,) camera index
    det: np.ndarray  # (M,) detection index within its camera
    xy: np.ndarray  # (M, 2)
    cov: np.ndarray  # (M, 2, 2)
    cls: np.ndarray  # (M,)
    score: np.ndarray  # (M,)
    reliable: np.ndarray  # (M,) bool, foot point judged visible
    cam_xy: np.ndarray = None  # (M, 2) floor point below each view's camera


def foot_height_ratio(cam: Camera, xyxy: np.ndarray, foot_xy: np.ndarray, height: np.ndarray) -> np.ndarray:
    """Box height / image height of an upright object of ``height`` standing at ``foot_xy`` (1 = consistent)."""
    uv, _ = cam.project(np.c_[foot_xy, height])
    return (xyxy[:, 3] - xyxy[:, 1]) / np.maximum(xyxy[:, 3] - uv[:, 1], 1e-3)


def lift_frame(
    cams: Sequence[Camera],
    dets: Sequence[Optional[Detections]],
    priors: Optional[Mapping[int, ClassPrior]] = None,
    method: str = "height_prior",
    px_sigma_frac: Optional[float] = None,
    params: AssocParams = AssocParams(),
) -> LiftedFrame:
    """Lift all cameras' detections of one frame. ``dets[i]`` belongs to ``cams[i]`` (None = no detections).

    Person-like views whose foot point looks occluded or cut off (see ``AssocParams``) are flagged unreliable
    and get ``unreliable_ray_sigma`` added along the camera ray to their covariance.
    """
    pri = priors or DEFAULT_PRIORS
    parts: Dict[str, list] = {k: [] for k in ("cam", "det", "xy", "cov", "cls", "score", "reliable", "cam_xy")}
    kw = {} if px_sigma_frac is None else {"px_sigma_frac": px_sigma_frac}
    for ci, (cam, d) in enumerate(zip(cams, dets)):
        if d is None or len(d.xyxy) == 0:
            continue
        cls = np.asarray(d.cls, dtype=np.int64)
        xyxy = np.asarray(d.xyxy, dtype=np.float64)
        xy, cov = lift_boxes(cam, xyxy, cls, method=method, priors=pri, **kw)
        rel = np.ones(len(xy), bool)
        pl = np.isin(cls, params.person_like)
        if pl.any() and params.foot_check:
            h = np.array([pri[int(c)].height for c in cls[pl]])
            ratio = foot_height_ratio(cam, xyxy[pl], xy[pl], h)
            bcut = truncation_flags(xyxy[pl], cam.width, cam.height)[3]
            rel[pl] = (ratio >= params.min_height_ratio) & ~bcut
        if params.reliable_range:
            rng = np.linalg.norm(xy - cam.ground_xy(), axis=1)
            rel &= rng <= np.array([params.reliable_range.get(int(c), np.inf) for c in cls])
        add = np.where(rel, 0.0, params.unreliable_ray_sigma**2)
        if params.ray_sigma:
            add = add + np.array([params.ray_sigma.get(int(c), 0.0) ** 2 for c in cls])
        if (add > 0).any():
            u = xy - cam.ground_xy()
            u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
            cov = cov + add[:, None, None] * np.einsum("ni,nj->nij", u, u)
        keep = (xyxy[:, 3] - xyxy[:, 1]) >= params.min_box_h
        if params.max_range:
            rng = np.linalg.norm(xy - cam.ground_xy(), axis=1)
            keep &= rng <= np.array([params.max_range.get(int(c), np.inf) for c in cls])
        idx = np.flatnonzero(keep)
        parts["cam"].append(np.full(len(idx), ci))
        parts["det"].append(idx)
        parts["xy"].append(xy[idx])
        parts["cov"].append(cov[idx])
        parts["cls"].append(cls[idx])
        parts["score"].append(np.asarray(d.score, dtype=np.float64)[idx])
        parts["reliable"].append(rel[idx])
        parts["cam_xy"].append(np.repeat(cam.ground_xy()[None], len(idx), axis=0))
    if not parts["cam"]:
        z = np.zeros(0, int)
        return LiftedFrame(
            z, z, np.zeros((0, 2)), np.zeros((0, 2, 2)), z, np.zeros(0), np.zeros(0, bool), np.zeros((0, 2))
        )
    return LiftedFrame(**{k: np.concatenate(v) for k, v in parts.items()})


def _inv2(C: np.ndarray) -> np.ndarray:
    a, b, c, d = C[..., 0, 0], C[..., 0, 1], C[..., 1, 0], C[..., 1, 1]
    det = a * d - b * c
    return np.stack([np.stack([d, -b], -1), np.stack([-c, a], -1)], -2) / det[..., None, None]


def maha2(xa: np.ndarray, Ca: np.ndarray, xb: np.ndarray, Cb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Squared Mahalanobis (n, m) under Ca[i] + Cb[j] and Euclidean distance (n, m), closed-form 2x2 inverse."""
    r = xa[:, None, :] - xb[None, :, :]
    S = Ca[:, None] + Cb[None, :]
    a, b, c, d = S[..., 0, 0], S[..., 0, 1], S[..., 1, 0], S[..., 1, 1]
    det = a * d - b * c
    rx, ry = r[..., 0], r[..., 1]
    d2 = (d * rx * rx - (b + c) * rx * ry + a * ry * ry) / det
    return d2, np.hypot(rx, ry)


def gated_cost(xa, Ca, xb, Cb, gate_chi2: float, max_dist: float) -> np.ndarray:
    d2, e = maha2(xa, Ca, xb, Cb)
    return np.where((d2 <= gate_chi2) & (e <= max_dist), d2, BIG)


def _make_cluster(fr: LiftedFrame, idx: Sequence[int], fp: FusionParams, params: AssocParams) -> Cluster:
    idx = list(idx)
    xy, cov = fuse_views(fr.xy[idx], fr.cov[idx], model_sigma=fp.model_sigma, huber_k=fp.huber_k)
    s = fr.score[idx]
    reliable = bool(fr.reliable[idx].any())
    if not reliable and params.triangulation_min_angle > 0 and len(idx) >= 2 and fr.cam_xy is not None:
        u = fr.xy[idx] - fr.cam_xy[idx]
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
        cross = np.abs(u[:, None, 0] * u[None, :, 1] - u[:, None, 1] * u[None, :, 0])  # |sin| of ray angles
        reliable = bool(cross.max() >= np.sin(np.radians(params.triangulation_min_angle)))
    score = float(1.0 - np.prod(1.0 - np.clip(s, 0.0, 1.0)))
    return Cluster(
        xy=xy,
        cov=cov,
        cls=int(fr.cls[idx[0]]),
        score=score if reliable else score * params.unreliable_score,
        reliable=reliable,
        members=[(int(fr.cam[i]), int(fr.det[i])) for i in idx],
        views_xy=fr.xy[idx],
        views_cov=fr.cov[idx],
        views_score=s,
    )


class _Groups:
    """Clusters under construction for one class."""

    def __init__(self, fr: LiftedFrame, fp: FusionParams, n_cams: int):
        self.fr, self.fp, self.n_cams = fr, fp, n_cams
        self.members: List[List[int]] = []
        self.xy: List[np.ndarray] = []
        self.cov: List[np.ndarray] = []

    def add(self, r: int) -> None:
        self.members.append([r])
        self.xy.append(self.fr.xy[r].copy())
        self.cov.append(self.fr.cov[r] + self.fp.model_sigma**2 * np.eye(2))

    def refit(self, j: int) -> None:
        """Information-weighted mean of the members (the robust Huber fusion runs once, in ``_make_cluster``)."""
        m = self.members[j]
        C = self.fr.cov[m] + self.fp.model_sigma**2 * np.eye(2)
        Info = _inv2(C)
        A = Info.sum(axis=0)
        cov = _inv2(A[None])[0]
        self.xy[j] = cov @ np.einsum("kij,kj->i", Info, self.fr.xy[m])
        self.cov[j] = cov

    def reliable(self) -> np.ndarray:
        return np.array([bool(self.fr.reliable[m].any()) for m in self.members], bool)

    def cam_mask(self) -> np.ndarray:
        M = np.zeros((len(self.members), self.n_cams), bool)
        for j, m in enumerate(self.members):
            M[j, self.fr.cam[m]] = True
        return M


def _gate_matrix(xa, Ca, rel_a, xb, Cb, rel_b, params: AssocParams, max_dist: float) -> np.ndarray:
    d2, e = maha2(xa, Ca + params.extra_sigma**2 * np.eye(2), xb, Cb)
    both = rel_a[:, None] & rel_b[None, :]
    lim = np.where(both, max_dist, max(max_dist, params.unreliable_max_dist))
    return np.where((d2 <= params.gate_chi2) & (e <= lim), d2, BIG)


def associate_frame(
    fr: LiftedFrame,
    params: AssocParams = AssocParams(),
    fusion: Optional[Mapping[int, FusionParams]] = None,
) -> List[Cluster]:
    """Group one frame's lifted detections into per-object clusters (see module docstring).

    Reliable views are associated first (camera by camera), then the unreliable ones, then disjoint clusters
    are merged.
    """
    fusion = fusion or DEFAULT_FUSION
    out: List[Cluster] = []
    n_cams = int(fr.cam.max()) + 1 if len(fr.cam) else 0
    for c in np.unique(fr.cls).tolist():
        fp = fusion[c]
        gd = params.max_dist[c]
        model = fp.model_sigma**2 * np.eye(2)
        G = _Groups(fr, fp, n_cams)
        rows_c = np.flatnonzero(fr.cls == c)
        for rel_pass in (True, False):
            rows = rows_c[fr.reliable[rows_c] == rel_pass]
            for cam in np.unique(fr.cam[rows]).tolist():
                dets = rows[fr.cam[rows] == cam]
                matched: Dict[int, int] = {}
                if G.members:
                    cost = _gate_matrix(
                        fr.xy[dets], fr.cov[dets] + model, fr.reliable[dets],
                        np.array(G.xy), np.array(G.cov), G.reliable(), params, gd,
                    )  # fmt: skip
                    cost[:, G.cam_mask()[:, cam]] = BIG  # one detection per camera per cluster
                    ri, cj = linear_sum_assignment(cost)
                    matched = {i: j for i, j in zip(ri.tolist(), cj.tolist()) if cost[i, j] < BIG}
                for i, r in enumerate(dets.tolist()):
                    if i in matched:
                        G.members[matched[i]].append(r)
                        G.refit(matched[i])
                    else:
                        G.add(r)
        if params.merge and len(G.members) > 1:
            _merge(G, params, gd)
        out.extend(_make_cluster(fr, g, fp, params) for g in G.members)
    return out


def _merge(G: _Groups, params: AssocParams, gd: float) -> None:
    """Greedily merge clusters with disjoint camera sets while the pair passes the gates."""
    while len(G.members) > 1:
        rel = G.reliable()
        xy, cov = np.array(G.xy), np.array(G.cov)
        C = _gate_matrix(xy, cov, rel, xy, cov, rel, params, gd)
        M = G.cam_mask()
        C[(M.astype(np.int32) @ M.T.astype(np.int32)) > 0] = BIG  # shared camera (incl. the diagonal)
        k = int(np.argmin(C))
        a, b = divmod(k, C.shape[1])
        if C[a, b] >= BIG:
            return
        a, b = min(a, b), max(a, b)
        G.members[a] = G.members[a] + G.members[b]
        G.refit(a)
        del G.members[b], G.xy[b], G.cov[b]
