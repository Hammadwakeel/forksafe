"""Ground-truth loader for SmartSpaces / AI City MTMC ``ground_truth.json``.

The raw file is ~305 MB of JSON (frame index -> list of objects). It is parsed once, streaming one frame per
line, into a compact columnar ``.npz`` index (~70 MB, loads in well under a second); later loads use the index.

Columns
-------
objects (one row per object per frame, sorted by frame):
    frame, oid, cls, loc (x, y, z centre, m), scale (sx, sy, sz, m), rot (roll, pitch, yaw, rad)
boxes (one row per visible 2D box, grouped by object row):
    obj (row into objects), cam (index into ``cameras``), xyxy (int pixels)
"""

from __future__ import annotations

import functools
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import orjson

_FRAME_LINE = re.compile(rb'^"\d+"\s*:\s*\[.*\],?$')

# GT object classes across the SmartSpaces warehouse scenes used here (append-only: ids are stored in caches).
# The detector is trained on the first four (DET_CLASSES); FourierGR1T2 (humanoid robot, 2025 Warehouse_016)
# and PalletTruck (MTMC_Tracking_2026 scenes) are GT-only classes in phase 1.
CLASSES: Tuple[str, ...] = ("Person", "Forklift", "Transporter", "NovaCarter", "FourierGR1T2", "PalletTruck")
DET_CLASSES: Tuple[str, ...] = CLASSES[:4]
CLASS_ID: Dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
CACHE_VERSION = 1  # class ids are append-only, so v1 caches stay valid


def _iter_frames(path: Path) -> Iterator[Tuple[int, list]]:
    """Yield (frame, objects) from ground_truth.json without loading the whole file.

    Fast path: one ``"frame": [...]`` entry per line (the released format). Falls back to a full parse
    if the file is not laid out that way.
    """
    with open(path, "rb") as f:
        first = f.readline().strip()
        pos = f.tell()
        second = f.readline().strip()
        f.seek(pos)
        if first != b"{" or not _FRAME_LINE.match(second):
            f.seek(0)
            data = orjson.loads(f.read())
            for k in sorted(data, key=int):
                yield int(k), data[k]
            return
        for line in f:
            line = line.strip()
            if not line or line == b"}":
                continue
            if line.endswith(b","):
                line = line[:-1]
            key, _, val = line.partition(b":")
            yield int(key.strip().strip(b'"')), orjson.loads(val)


def build_gt_cache(json_path: str | Path, cache_path: str | Path, cameras: Optional[Sequence[str]] = None) -> Path:
    """Convert ground_truth.json into the columnar npz index. ``cameras`` fixes the camera index order."""
    json_path, cache_path = Path(json_path), Path(cache_path)
    cam_index: Dict[str, int] = {c: i for i, c in enumerate(cameras)} if cameras else {}
    frame, oid, cls, loc, scale, rot = [], [], [], [], [], []
    b_obj, b_cam, b_xyxy = [], [], []
    row = 0
    for fi, objs in _iter_frames(json_path):
        for o in objs:
            frame.append(fi)
            oid.append(int(o["object id"]))
            if o["object type"] not in CLASS_ID:
                raise ValueError(f"unknown object type {o['object type']!r} (add it to gt.CLASSES)")
            cls.append(CLASS_ID[o["object type"]])
            loc.append(o["3d location"])
            scale.append(o["3d bounding box scale"])
            rot.append(o["3d bounding box rotation"])
            for cam, box in o.get("2d bounding box visible", {}).items():
                if cam not in cam_index:
                    cam_index[cam] = len(cam_index)
                b_obj.append(row)
                b_cam.append(cam_index[cam])
                b_xyxy.append(box)
            row += 1
    frame_a = np.asarray(frame, dtype=np.int32)
    order = np.argsort(frame_a, kind="stable")
    if not np.all(order == np.arange(len(order))):
        raise ValueError("ground truth frames are not in increasing order; unsupported layout")
    cams_sorted = sorted(cam_index, key=cam_index.get)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        version=np.int32(CACHE_VERSION),
        frame=frame_a,
        oid=np.asarray(oid, dtype=np.int32),
        cls=np.asarray(cls, dtype=np.int8),
        loc=np.asarray(loc, dtype=np.float64),
        scale=np.asarray(scale, dtype=np.float32),
        rot=np.asarray(rot, dtype=np.float32),
        box_obj=np.asarray(b_obj, dtype=np.int32),
        box_cam=np.asarray(b_cam, dtype=np.int8),
        box_xyxy=np.asarray(b_xyxy, dtype=np.int16),
        cameras=np.asarray(cams_sorted),
        source_size=np.int64(json_path.stat().st_size),
    )
    os.replace(tmp, cache_path)
    return cache_path


@dataclass
class GroundTruth:
    frame: np.ndarray
    oid: np.ndarray
    cls: np.ndarray
    loc: np.ndarray
    scale: np.ndarray
    rot: np.ndarray
    box_obj: np.ndarray
    box_cam: np.ndarray
    box_xyxy: np.ndarray
    cameras: List[str]

    def __post_init__(self) -> None:
        self.num_frames = int(self.frame.max()) + 1 if len(self.frame) else 0
        self._frame_start = np.searchsorted(self.frame, np.arange(self.num_frames + 1))
        self.cam_index = {c: i for i, c in enumerate(self.cameras)}
        self.box_frame = self.frame[self.box_obj]

    # -------------------------------------------------------------- per frame
    def rows(self, frame: int) -> slice:
        return slice(int(self._frame_start[frame]), int(self._frame_start[frame + 1]))

    def ground_xy(self) -> np.ndarray:
        """Floor position (x, y) of every object row."""
        return self.loc[:, :2]

    def camera_boxes(self, camera: str, frames: Optional[Tuple[int, int]] = None) -> Dict[str, np.ndarray]:
        """All GT boxes of one camera (optionally frames in [lo, hi)). Keys: frame, obj, oid, cls, xyxy."""
        m = self.box_cam == self.cam_index[camera]
        if frames is not None:
            m &= (self.box_frame >= frames[0]) & (self.box_frame < frames[1])
        obj = self.box_obj[m]
        return {
            "frame": self.box_frame[m],
            "obj": obj,
            "oid": self.oid[obj],
            "cls": self.cls[obj],
            "xyxy": self.box_xyxy[m].astype(np.float64),
        }

    def tracks(self, classes: Optional[Sequence[int]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Dense trajectories: (ids (M,), cls (M,), xy (num_frames, M, 2) with NaN where absent)."""
        m = np.ones(len(self.oid), bool) if classes is None else np.isin(self.cls, list(classes))
        ids, inv = np.unique(self.oid[m], return_inverse=True)
        xy = np.full((self.num_frames, len(ids), 2), np.nan)
        xy[self.frame[m], inv] = self.loc[m, :2]
        cls_of = np.zeros(len(ids), dtype=np.int8)
        cls_of[inv] = self.cls[m]
        return ids, cls_of, xy


def load_gt(json_path: str | Path, cache_path: str | Path | None = None, cameras: Optional[Sequence[str]] = None):
    """Load ground truth, building/refreshing the npz index next to ``cache_path`` when needed."""
    json_path = Path(json_path)
    cache_path = Path(cache_path) if cache_path else json_path.with_suffix(".forksafe.npz")
    return _load_cached(str(json_path), str(cache_path), tuple(cameras) if cameras else None)


@functools.lru_cache(maxsize=2)
def _load_cached(json_path: str, cache_path: str, cameras: Optional[Tuple[str, ...]]) -> GroundTruth:
    cp = Path(cache_path)
    src_size = Path(json_path).stat().st_size if Path(json_path).exists() else None
    rebuild = not cp.exists()
    if not rebuild:
        with np.load(cp) as z:
            if int(z["version"]) != CACHE_VERSION or (src_size is not None and int(z["source_size"]) != src_size):
                rebuild = True
    if rebuild:
        build_gt_cache(json_path, cp, cameras)
    with np.load(cp) as z:
        return GroundTruth(
            frame=z["frame"],
            oid=z["oid"],
            cls=z["cls"],
            loc=z["loc"],
            scale=z["scale"],
            rot=z["rot"],
            box_obj=z["box_obj"],
            box_cam=z["box_cam"],
            box_xyxy=z["box_xyxy"],
            cameras=[str(c) for c in z["cameras"]],
        )


def box_corners(loc: np.ndarray, scale: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """8 corners (N, 8, 3) of yaw-rotated 3D boxes. ``loc`` is the box centre, ``scale`` (sx, sy, sz)."""
    loc, scale, yaw = np.atleast_2d(loc), np.atleast_2d(scale), np.atleast_1d(yaw)
    signs = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
    local = signs[None] * scale[:, None, :]
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    x = local[..., 0] * c - local[..., 1] * s
    y = local[..., 0] * s + local[..., 1] * c
    return np.stack([x, y, local[..., 2]], axis=-1) + loc[:, None, :]
