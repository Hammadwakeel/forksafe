"""Shared fixtures. Dataset-backed tests skip when the (never committed) dataset is absent."""

from __future__ import annotations

import numpy as np
import pytest

from forksafe.calibration import Camera
from forksafe.config import load_config


def look_at_camera(center, target, f=1000.0, width=1920, height=1080, cid="synthetic") -> Camera:
    """Pinhole camera at ``center`` looking at ``target`` (world z up, image y down)."""
    c = np.asarray(center, float)
    fwd = np.asarray(target, float) - c
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    t = -R @ c
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
    return Camera(id=cid, K=K, Rt=np.c_[R, t], width=width, height=height)


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def dataset(cfg):
    if not (cfg.calibration.exists() and (cfg.ground_truth.exists() or cfg.gt_cache.exists())):
        pytest.skip("Warehouse_015 dataset not available (set FORKSAFE_DATASET)")
    from forksafe.calibration import load_calibration
    from forksafe.gt import load_gt

    cams = load_calibration(cfg.calibration)
    gt = load_gt(cfg.ground_truth, cfg.gt_cache, list(cams))
    return cams, gt
