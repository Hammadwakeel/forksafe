"""Per-camera tracking + naive cross-camera merge: the comparison baseline of design E6.

Per camera: an IoU tracker on 2D boxes (Hungarian on 1 - IoU, gate ``min_iou``; a track is confirmed after
``n_init`` consecutive matches and dropped after ``max_age`` missed steps), i.e. the motion-free core of
SORT/ByteTrack. Each confirmed per-camera track is lifted to the floor every step (bottom-centre homography,
the usual practice). Naive merge: per step and class, lifted tracks of different cameras closer than
``merge_dist`` are linked (single linkage); a global identity is the identity already held by the oldest linked
per-camera track, otherwise a new one; the output position is the mean of the linked positions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .association import Detections
from .calibration import Camera
from .lifting import lift_boxes
from .mtmc import TrackingOutput


@dataclass(frozen=True)
class BaselineParams:
    min_iou: float = 0.3
    n_init: int = 3
    max_age: int = 10  # steps
    merge_dist: float = 1.0  # m


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


class IoUTracker:
    def __init__(self, p: BaselineParams):
        self.p = p
        self.next_id = 1
        self.tracks: List[dict] = []  # {id, box, cls, hits, miss}

    def step(self, det: Optional[Detections]) -> List[Tuple[int, np.ndarray, int]]:
        boxes = det.xyxy if det is not None else np.zeros((0, 4))
        cls = det.cls if det is not None else np.zeros(0, int)
        matched: Dict[int, int] = {}
        if self.tracks and len(boxes):
            tb = np.array([t["box"] for t in self.tracks])
            tc = np.array([t["cls"] for t in self.tracks])
            iou = iou_matrix(tb, boxes)
            iou[tc[:, None] != cls[None, :]] = 0.0
            ri, cj = linear_sum_assignment(-iou)
            matched = {i: j for i, j in zip(ri.tolist(), cj.tolist()) if iou[i, j] >= self.p.min_iou}
        keep = []
        for i, t in enumerate(self.tracks):
            if i in matched:
                t["box"], t["hits"], t["miss"] = boxes[matched[i]], t["hits"] + 1, 0
            else:
                t["miss"] += 1
                if t["hits"] < self.p.n_init or t["miss"] > self.p.max_age:
                    continue
            keep.append(t)
        used = set(matched.values())
        for j in range(len(boxes)):
            if j not in used:
                keep.append({"id": self.next_id, "box": boxes[j], "cls": int(cls[j]), "hits": 1, "miss": 0})
                self.next_id += 1
        self.tracks = keep
        return [(t["id"], t["box"], t["cls"]) for t in self.tracks if t["hits"] >= self.p.n_init and t["miss"] == 0]


def _find(parent: List[int], i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def run_baseline(
    cams: Sequence[Camera],
    source: Iterator[Tuple[int, List[Optional[Detections]]]],
    p: BaselineParams = BaselineParams(),
) -> TrackingOutput:
    trackers = [IoUTracker(p) for _ in cams]
    gid_of: Dict[Tuple[int, int], int] = {}
    first_seen: Dict[Tuple[int, int], int] = {}
    next_gid = 1
    out = TrackingOutput(np.zeros(0, int), [], [], [])
    frames = []
    for t, (f, dets) in enumerate(source):
        keys, xys, clss = [], [], []
        for ci, (cam, trk) in enumerate(zip(cams, trackers)):
            tr = trk.step(dets[ci])
            if not tr:
                continue
            box = np.array([b for _, b, _ in tr])
            cl = np.array([c for _, _, c in tr])
            xy, _ = lift_boxes(cam, box, cl, method="homography")
            for (tid, _, c), p_xy in zip(tr, xy):
                keys.append((ci, tid))
                first_seen.setdefault((ci, tid), t)
                xys.append(p_xy)
                clss.append(c)
        ids, cls_out, xy_out = [], [], []
        if keys:
            xys_a, cls_a = np.array(xys), np.array(clss)
            parent = list(range(len(keys)))
            d = np.linalg.norm(xys_a[:, None] - xys_a[None], axis=2)
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    if keys[i][0] != keys[j][0] and cls_a[i] == cls_a[j] and d[i, j] <= p.merge_dist:
                        parent[_find(parent, i)] = _find(parent, j)
            groups: Dict[int, List[int]] = {}
            for i in range(len(keys)):
                groups.setdefault(_find(parent, i), []).append(i)
            for members in groups.values():
                held = [k for k in (keys[i] for i in members) if k in gid_of]
                if held:
                    g = gid_of[min(held, key=lambda k: first_seen[k])]
                else:
                    g = next_gid
                    next_gid += 1
                for i in members:
                    gid_of.setdefault(keys[i], g)
                if g in ids:  # two groups claim one identity this step: the first one keeps it
                    continue
                ids.append(g)
                cls_out.append(int(cls_a[members[0]]))
                xy_out.append(xys_a[members].mean(axis=0))
        frames.append(f)
        out.ids.append(np.array(ids, dtype=np.int64))
        out.cls.append(np.array(cls_out, dtype=np.int64))
        out.xy.append(np.array(xy_out).reshape(-1, 2))
    out.frames = np.array(frames)
    return out
