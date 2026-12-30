"""Camera calibration (NVIDIA PhysicalAI-SmartSpaces / AI City MTMC format) and world<->image projection.

World frame: metres, z up, floor at z = 0. Each sensor provides

* ``intrinsicMatrix`` K (3x3) and ``extrinsicMatrix`` [R | t] (3x4, world -> camera),
* ``cameraMatrix`` P = K [R | t] normalised so that P[2, 3] = 1,
* ``homography`` H = P[:, (0, 1, 3)] mapping floor points (x, y, 1) to pixels,
* ``scaleFactor`` / ``translationToGlobalCoordinates`` mapping world metres to floor-plan (map.png) pixels.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

ArrayF = np.ndarray
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Camera:
    """One calibrated pinhole camera (no lens distortion in this dataset)."""

    id: str
    K: ArrayF  # (3, 3)
    Rt: ArrayF  # (3, 4) world -> camera
    width: int = 1920
    height: int = 1080
    scale_factor: float = 1.0  # map pixels per metre
    map_translation: Tuple[float, float] = (0.0, 0.0)  # metres added before scaling to map pixels
    P: ArrayF = field(init=False, repr=False)
    H: ArrayF = field(init=False, repr=False)  # floor (x, y, 1) -> image
    H_inv: ArrayF = field(init=False, repr=False)  # image -> floor
    center: ArrayF = field(init=False, repr=False)  # camera centre in world (3,)

    def __post_init__(self) -> None:
        P = self.K @ self.Rt
        P = P / P[2, 3]
        H = P[:, [0, 1, 3]]
        R, t = self.Rt[:, :3], self.Rt[:, 3]
        object.__setattr__(self, "P", P)
        object.__setattr__(self, "H", H)
        object.__setattr__(self, "H_inv", np.linalg.inv(H))
        object.__setattr__(self, "center", -R.T @ t)

    # ------------------------------------------------------------------ projection
    def project(self, xyz: ArrayF) -> Tuple[ArrayF, ArrayF]:
        """Project world points (N, 3) to pixels (N, 2); also returns camera-frame depth (N,)."""
        xyz = np.atleast_2d(np.asarray(xyz, dtype=np.float64))
        Xc = xyz @ self.Rt[:, :3].T + self.Rt[:, 3]
        uvw = Xc @ self.K.T
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = uvw[:, :2] / uvw[:, 2:3]
        return uv, Xc[:, 2]

    def image_to_plane(self, uv: ArrayF, z: float | ArrayF = 0.0) -> ArrayF:
        """Back-project pixels (N, 2) onto the horizontal plane at height ``z`` (scalar or (N,)). Returns (N, 2)."""
        uv = np.atleast_2d(np.asarray(uv, dtype=np.float64))
        z = np.broadcast_to(np.asarray(z, dtype=np.float64), (uv.shape[0],))
        if np.all(z == 0.0):
            X = np.c_[uv, np.ones(len(uv))] @ self.H_inv.T
            return X[:, :2] / X[:, 2:3]
        origin, d = self.rays(uv)
        s = (z - origin[2]) / d[:, 2]
        return origin[:2] + s[:, None] * d[:, :2]

    def rays(self, uv: ArrayF) -> Tuple[ArrayF, ArrayF]:
        """World-frame viewing rays through pixels: origin (3,), unit directions (N, 3)."""
        uv = np.atleast_2d(np.asarray(uv, dtype=np.float64))
        dc = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(self.K).T
        dw = dc @ self.Rt[:, :3]  # R^T d
        dw /= np.linalg.norm(dw, axis=1, keepdims=True)
        return self.center, dw

    def plane_jacobian(self, uv: ArrayF, z: float | ArrayF = 0.0, eps: float = 0.5) -> ArrayF:
        """d(x, y)/d(u, v) of the image->plane(z) mapping at pixels (N, 2) (central differences). (N, 2, 2)."""
        uv = np.atleast_2d(np.asarray(uv, dtype=np.float64))
        z = np.broadcast_to(np.asarray(z, dtype=np.float64), (uv.shape[0],))
        J = np.empty((len(uv), 2, 2))
        for c in range(2):
            d = np.zeros(2)
            d[c] = eps
            J[:, :, c] = (self.image_to_plane(uv + d, z) - self.image_to_plane(uv - d, z)) / (2 * eps)
        return J

    def vertical_vanishing_point(self) -> ArrayF:
        """Image of the world vertical direction (u, v); vertical lines in the scene pass through it."""
        V = self.P[:, 2]
        return V[:2] / V[2]

    def ground_xy(self) -> ArrayF:
        """Camera centre projected on the floor (2,)."""
        return self.center[:2]

    def world_to_map(self, xy: ArrayF) -> ArrayF:
        """World metres (N, 2) -> floor-plan pixel coordinates (N, 2) as defined by the dataset."""
        xy = np.atleast_2d(np.asarray(xy, dtype=np.float64))
        return (xy + np.asarray(self.map_translation)) * self.scale_factor


def _attr(sensor: dict, name: str, default: str) -> str:
    for a in sensor.get("attributes", []):
        if a.get("name") == name:
            return str(a.get("value"))
    return default


def load_calibration(path: str | Path, strict: bool = False) -> Dict[str, Camera]:
    """Load ``calibration.json``; returns {camera_id: Camera} in file order.

    Geometry is always built from ``intrinsicMatrix`` and ``extrinsicMatrix``. In the 2025 scenes the file's
    ``cameraMatrix`` equals K [R|t]; in the MTMC_Tracking_2026 scenes it does not (see ``eval_geometry``
    projection checks): on the 2026_Warehouse_020 development scene K [R|t] matches the GT 2D boxes slightly
    better (person top-edge |dv| p50 1.1 px vs 1.9 px with the file matrix). ``strict`` raises instead.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    cams: Dict[str, Camera] = {}
    mismatched = []
    for s in data["sensors"]:
        if s.get("type", "camera") != "camera":
            continue
        tr = s.get("translationToGlobalCoordinates", {"x": 0.0, "y": 0.0})
        cam = Camera(
            id=s["id"],
            K=np.asarray(s["intrinsicMatrix"], dtype=np.float64),
            Rt=np.asarray(s["extrinsicMatrix"], dtype=np.float64),
            width=int(float(_attr(s, "frameWidth", "1920"))),
            height=int(float(_attr(s, "frameHeight", "1080"))),
            scale_factor=float(s.get("scaleFactor", 1.0)),
            map_translation=(float(tr["x"]), float(tr["y"])),
        )
        if "cameraMatrix" in s:
            P_file = np.asarray(s["cameraMatrix"], dtype=np.float64)
            if not np.allclose(P_file, cam.P, rtol=1e-6, atol=1e-6 * np.abs(P_file).max()):
                if strict:
                    raise ValueError(f"{cam.id}: cameraMatrix != K [R|t] (calibration file inconsistent)")
                mismatched.append(cam.id)
        cams[cam.id] = cam
    if mismatched:
        log.warning("cameraMatrix != K [R|t] for %d cameras; using K [R|t]: %s", len(mismatched), mismatched)
    return cams
