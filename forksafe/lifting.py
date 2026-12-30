"""Ground-plane lifting of 2D boxes and multi-view fusion of the per-camera floor positions.

Per camera (``lift_boxes``)
    * ``homography`` (baseline): bottom-centre of the box through the floor homography (z = 0). Exact for an
      upright object whose floor contact is at the box bottom-centre (a person seen with feet visible).
    * ``height_prior``: for an extended object (forklift, robot) the box bottom is its *nearest* bottom
      edge and, for a camera above the object, the box top is its *farthest* top edge. With the class height
      prior h the bottom point b (plane z = 0) and the top point t (plane z = h) bracket the object and the
      centre is (b + t) / 2. When the bottom (or top) of the box is cut by the image border only the other
      edge is used, shifted by the class footprint radius r along the camera's viewing direction.
      The camera pitch enters through the viewing rays, so no per-camera tuning is involved. The bottom/top
      points lie on the object's vertical axis through the vertical vanishing point (``axis_points``).

Each estimate carries a 2x2 covariance from the Jacobian of the image->plane mapping and an assumed pixel
noise (proportional to box height), so far-away / grazing views get large, elongated uncertainty.

Multi-view (``fuse_views``)
    Confidence-weighted least squares over the per-camera Gaussian estimates (information-form intersection
    of the cameras' ground rays), with Huber-weighted IRLS on the Mahalanobis residuals for robustness to a
    camera whose box bottom is occluded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .calibration import Camera
from .gt import CLASSES


@dataclass(frozen=True)
class ClassPrior:
    height: float  # m, object height (top of the box above the floor)
    radius: float  # m, floor offset between the visible box edge and the object centre along the view ray
    use_top: bool  # combine bottom and top edges (extended objects) or bottom only (persons)


# Defaults are the training-segment (frames 0-4499) GT means; ``estimate_priors`` recomputes them.
DEFAULT_PRIORS: Dict[int, ClassPrior] = {
    0: ClassPrior(height=1.75, radius=0.0, use_top=False),  # Person
    1: ClassPrior(height=2.15, radius=0.6, use_top=True),  # Forklift
    2: ClassPrior(height=0.20, radius=0.5, use_top=True),  # Transporter
    3: ClassPrior(height=0.48, radius=0.3, use_top=True),  # NovaCarter
    4: ClassPrior(height=1.75, radius=0.0, use_top=False),  # FourierGR1T2 humanoid: lifted like a person
    5: ClassPrior(height=1.6, radius=0.5, use_top=True),  # PalletTruck (2026 scenes): vehicle-like
}

METHODS = ("homography", "height_prior")


@dataclass(frozen=True)
class FusionParams:
    model_sigma: float  # m, isotropic lifting-model noise added to every view's covariance
    huber_k: float  # Huber threshold on the Mahalanobis residual


# Selected on training frames 0-4499 (every 60th frame) by ``eval_geometry.select_fusion_params``
# (grid: px_sigma_frac {0.02, 0.05, 0.1} x model_sigma {0.05, 0.15, 0.3, 0.6} x huber_k {1, 2, 4}; min mean error).
PX_SIGMA_FRAC = 0.02
# Foot/top points on the vertical-vanishing-point axis for ``height_prior`` (see ``axis_points``). Chosen on
# training frames (every 30th): person fused p50 0.065 -> 0.050 m, vehicles unchanged or better.
USE_VP_AXIS = True
DEFAULT_FUSION: Dict[int, FusionParams] = {
    0: FusionParams(0.05, 1.0),  # Person
    1: FusionParams(0.15, 1.0),  # Forklift
    2: FusionParams(0.30, 1.0),  # Transporter
    3: FusionParams(0.05, 4.0),  # NovaCarter
    4: FusionParams(0.05, 1.0),  # FourierGR1T2: person parameters (no humanoid in the training scene)
    5: FusionParams(0.15, 1.0),  # PalletTruck: forklift parameters (no pallet truck in the training scene)
}


def truncation_flags(xyxy: np.ndarray, width: int, height: int, margin: float = 2.0) -> Tuple[np.ndarray, ...]:
    """Boolean (left, top, right, bottom) flags: box edge within ``margin`` px of the image border."""
    x1, y1, x2, y2 = xyxy.T
    return x1 <= margin, y1 <= margin, x2 >= width - 1 - margin, y2 >= height - 1 - margin


def axis_points(cam: Camera, xyxy: np.ndarray, use_vp: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Bottom and top points of an upright object's vertical axis inside its box (N, 2) each.

    With a tilted camera, scene verticals converge to the vertical vanishing point, so the object's axis is
    the line through the box centre and that point, not the image column through the box centre. The axis
    is intersected with the box's bottom and top edges.
    """
    uc = 0.5 * (xyxy[:, 0] + xyxy[:, 2])
    vc = 0.5 * (xyxy[:, 1] + xyxy[:, 3])
    if not use_vp:
        return np.c_[uc, xyxy[:, 3]], np.c_[uc, xyxy[:, 1]]
    vu, vv = cam.vertical_vanishing_point()
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = (vu - uc) / (vv - vc)  # du/dv along the axis
    slope = np.where(np.isfinite(slope), slope, 0.0)
    ub = np.clip(uc + slope * (xyxy[:, 3] - vc), xyxy[:, 0], xyxy[:, 2])
    ut = np.clip(uc + slope * (xyxy[:, 1] - vc), xyxy[:, 0], xyxy[:, 2])
    return np.c_[ub, xyxy[:, 3]], np.c_[ut, xyxy[:, 1]]


def lift_boxes(
    cam: Camera,
    xyxy: np.ndarray,
    cls: np.ndarray,
    method: str = "height_prior",
    priors: Optional[Mapping[int, ClassPrior]] = None,
    px_sigma_frac: float = PX_SIGMA_FRAC,
    px_sigma_min: float = 2.0,
    use_vp: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Lift boxes (N, 4) of one camera to floor centres. Returns xy (N, 2) and covariance (N, 2, 2)."""
    if method not in METHODS:
        raise ValueError(f"unknown lifting method {method!r}")
    priors = priors or DEFAULT_PRIORS
    xyxy = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    cls = np.asarray(cls).reshape(-1)
    n = len(xyxy)
    if use_vp is None:  # the plain homography method is the classic bottom-centre baseline
        use_vp = USE_VP_AXIS and method == "height_prior"
    bottom, top = axis_points(cam, xyxy, use_vp)
    sigma = np.maximum(px_sigma_min, px_sigma_frac * (xyxy[:, 3] - xyxy[:, 1]))
    S_px = np.zeros((n, 2, 2))
    S_px[:, 0, 0] = S_px[:, 1, 1] = sigma**2

    b = cam.image_to_plane(bottom, 0.0)
    Jb = cam.plane_jacobian(bottom, 0.0)
    cov_b = Jb @ S_px @ Jb.transpose(0, 2, 1)
    if method == "homography":
        return b, cov_b

    h = np.array([priors[int(c)].height for c in cls])
    r = np.array([priors[int(c)].radius for c in cls])
    use_top = np.array([priors[int(c)].use_top for c in cls], dtype=bool)
    _, t_cut, _, b_cut = truncation_flags(xyxy, cam.width, cam.height)
    t = cam.image_to_plane(top, h)
    Jt = cam.plane_jacobian(top, h)
    cov_t = Jt @ S_px @ Jt.transpose(0, 2, 1)
    cxy = cam.ground_xy()
    away = b - cxy
    away /= np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9)
    # A top edge lifted to z = h is only meaningful when the camera is above the object top.
    top_ok = (~t_cut) & (cam.center[2] > h + 0.1)

    xy = b + r[:, None] * away
    cov = cov_b.copy()
    both = use_top & top_ok & ~b_cut
    xy[both] = 0.5 * (b[both] + t[both])
    cov[both] = 0.25 * (cov_b[both] + cov_t[both])
    only_top = top_ok & b_cut
    xy[only_top] = t[only_top] - r[only_top, None] * away[only_top]
    cov[only_top] = cov_t[only_top]
    return xy, cov


def fuse_views(
    xy: np.ndarray,
    cov: np.ndarray,
    weights: Optional[np.ndarray] = None,
    model_sigma: float = 0.15,
    huber_k: float = 2.0,
    iters: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fuse K per-camera estimates (K, 2) with covariances (K, 2, 2) of ONE object.

    Minimises sum_k w_k * rho_huber(||xy_k - x||_{Sigma_k^-1}) by IRLS. ``model_sigma`` (m) is added
    isotropically to every covariance (lifting-model error). Returns fused xy (2,) and its covariance (2, 2).
    """
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    k = len(xy)
    w = np.ones(k) if weights is None else np.asarray(weights, dtype=np.float64)
    C = np.asarray(cov, dtype=np.float64).reshape(k, 2, 2) + model_sigma**2 * np.eye(2)
    Info = np.linalg.inv(C)
    if k == 1:
        return xy[0].copy(), C[0]
    # IRLS from the plain information-weighted solution, re-weighting by the Huber weights of the residuals.
    A = w[:, None, None] * Info
    x = np.linalg.solve(A.sum(axis=0), np.einsum("kij,kj->i", A, xy))
    rw = np.ones(k)
    for _ in range(iters):
        r = xy - x
        m = np.sqrt(np.einsum("ki,kij,kj->k", r, Info, r))
        rw = np.where(m <= huber_k, 1.0, huber_k / np.maximum(m, 1e-12))
        A = (w * rw)[:, None, None] * Info
        x_new = np.linalg.solve(A.sum(axis=0), np.einsum("kij,kj->i", A, xy))
        done = bool(np.max(np.abs(x_new - x)) <= 1e-5 + 1e-8 * np.max(np.abs(x)))
        x = x_new
        if done:
            break
    A_sum = ((w * rw)[:, None, None] * Info).sum(axis=0)
    return x, np.linalg.inv(A_sum)


def estimate_priors(
    cls: np.ndarray, scale: np.ndarray, base: Optional[Mapping[int, ClassPrior]] = None
) -> Dict[int, ClassPrior]:
    """Class height priors = mean GT 3D box height per class (call with training-segment rows only)."""
    base = base or DEFAULT_PRIORS
    out: Dict[int, ClassPrior] = {}
    for c in range(len(CLASSES)):
        m = cls == c
        p = base[c]
        if m.any():
            out[c] = ClassPrior(height=float(np.mean(scale[m, 2])), radius=p.radius, use_top=p.use_top)
        else:
            out[c] = p
    return out


def fit_radius(
    gt_xy: np.ndarray, est_xy: np.ndarray, cam_xy: Sequence[np.ndarray], robust: bool = True
) -> Optional[float]:
    """Footprint radius r minimising the along-ray error of bottom-only estimates (training data only)."""
    if len(gt_xy) == 0:
        return None
    away = est_xy - np.asarray(cam_xy)
    away /= np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9)
    along = np.einsum("ki,ki->k", gt_xy - est_xy, away)
    return float(np.median(along) if robust else np.mean(along))
