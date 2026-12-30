"""System safety alerts from BEV tracks and event-level evaluation against GT events (design §3.5).

Definitions (pre-registered in docs/design.md §3.5 on 2026-12-30, before any system safety result):

* the conflict rule of ``safety.py`` runs on confirmed tracks at the tracker rate: person tracks vs vehicle
  tracks of ``vehicle_classes``; footprint = class footprint (sx, sy) given by the caller; heading = direction
  of the 0.5 s causal velocity while faster than ``v_min``, else the last such heading (0 before the first);
* a pair alerts at step t when >= k of its last n steps are conflict steps; a maximal alerting run = one alert;
* each step, tracks are assigned to same-class GT objects (Hungarian, floor distance, 1 m gate); an alert matches
  a GT event if at some alerting frame inside [start - pre_s, end + post_s] of the event its person and
  vehicle tracks are assigned to the event's person and vehicle;
* recall = detected GT events / GT events; precision = alerts matching >= 1 GT event / alerts;
  lead time = (closest-approach frame - first matching alerting frame) / video fps (negative = late).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .gt import CLASS_ID, GroundTruth
from .mtmc import TrackingOutput
from .safety import ConflictEvent, SafetyRule, causal_velocity, conflict_masks, runs


@dataclass(frozen=True)
class Alert:
    person_tid: int
    vehicle_tid: int
    start: int  # first alerting video frame
    end: int  # last alerting video frame
    steps: Tuple[int, ...]  # alerting step indices

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("steps")
        return d


def dense_tracks(out: TrackingOutput, classes: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Track ids (M,) of the given classes and positions (T, M, 2), NaN where a track is not output."""
    ids = np.unique(np.concatenate([i[np.isin(c, list(classes))] for i, c in zip(out.ids, out.cls)] + [np.zeros(0)]))
    ids = ids.astype(np.int64)
    xy = np.full((len(out.frames), len(ids), 2), np.nan)
    for t, (i, c, p) in enumerate(zip(out.ids, out.cls, out.xy)):
        m = np.isin(c, list(classes))
        if m.any():
            xy[t, np.searchsorted(ids, i[m])] = p[m]
    return ids, xy


def heading_from_velocity(v: np.ndarray, v_min: float) -> np.ndarray:
    """v (T, V, 2) -> yaw (T, V): velocity direction while faster than v_min, else the last such, else 0."""
    T, V = v.shape[:2]
    yaw = np.zeros((T, V))
    last = np.zeros(V)
    for t in range(T):
        sp = np.linalg.norm(v[t], axis=1)
        mv = np.isfinite(sp) & (sp > v_min)
        last = np.where(mv, np.arctan2(v[t, :, 1], v[t, :, 0]), last)
        yaw[t] = last
    return yaw


def hysteresis(conflict: np.ndarray, k: int, n: int) -> np.ndarray:
    """(T, ...) bool -> alerting (T, ...): >= k conflict steps among the last n (incl. the current)."""
    c = np.cumsum(conflict.astype(np.int32), axis=0)
    prev = np.concatenate([np.zeros((n,) + c.shape[1:], np.int32), c[:-n]], axis=0) if n <= len(c) else 0 * c
    return (c - prev[: len(c)]) >= k


def system_alerts(
    out: TrackingOutput,
    rule: SafetyRule,
    footprint: Mapping[int, Tuple[float, float]],
    k: int,
    n: int,
    vehicle_classes: Sequence[str] = ("Forklift",),
    exclude_occupants: bool = True,
) -> Tuple[List[Alert], Dict[str, float]]:
    """Alerts from tracks. ``rule.fps`` must be the tracker rate (steps per second)."""
    pid, pxy = dense_tracks(out, [CLASS_ID["Person"]])
    vcls = [CLASS_ID[c] for c in vehicle_classes]
    alerts: List[Alert] = []
    stats: Dict[str, float] = {"person_tracks": len(pid), "vehicle_tracks": 0, "occupant_pairs": 0}
    if not len(pid):
        return alerts, stats
    vid_all, vxy_all, half_all = [], [], []
    for c in vcls:
        vid, vxy = dense_tracks(out, [c])
        vid_all.append(vid)
        vxy_all.append(vxy)
        half_all.append(np.broadcast_to(0.5 * np.asarray(footprint[c], float), vxy.shape))
    vid = np.concatenate(vid_all)
    stats["vehicle_tracks"] = len(vid)
    if not len(vid):
        return alerts, stats
    vxy = np.concatenate(vxy_all, axis=1)
    half = np.concatenate(half_all, axis=1)
    yaw = heading_from_velocity(causal_velocity(vxy, rule.window, rule.fps), rule.v_min)
    masks = conflict_masks(pxy, vxy, half, yaw, rule)
    conflict = masks["conflict"]
    if exclude_occupants:
        stats["occupant_pairs"] = int(masks["occupant"].sum())
        conflict = conflict & ~masks["occupant"][None]
    alerting = hysteresis(conflict, k, n)
    stats["conflict_steps"] = int(conflict.sum())
    for p, v in zip(*np.nonzero(alerting.any(axis=0))):
        for s, e in runs(alerting[:, p, v]):
            alerts.append(
                Alert(int(pid[p]), int(vid[v]), int(out.frames[s]), int(out.frames[e]), tuple(range(s, e + 1)))
            )
    alerts.sort(key=lambda a: (a.start, a.person_tid, a.vehicle_tid))
    stats["alerts"] = len(alerts)
    return alerts, stats


def assign_tracks(
    gt: GroundTruth, out: TrackingOutput, classes: Sequence[int], gate: float = 1.0
) -> List[Dict[int, int]]:
    """Per step: {track id: GT object id} by same-class Hungarian matching on floor distance (<= gate m)."""
    res: List[Dict[int, int]] = []
    for t, f in enumerate(out.frames.tolist()):
        r = gt.rows(f)
        amap: Dict[int, int] = {}
        for c in classes:
            gm = gt.cls[r] == c
            pm = out.cls[t] == c
            if not gm.any() or not pm.any():
                continue
            g_xy, g_id = gt.loc[r][gm, :2], gt.oid[r][gm]
            p_xy, p_id = out.xy[t][pm], out.ids[t][pm]
            d = np.linalg.norm(p_xy[:, None] - g_xy[None], axis=2)
            ri, cj = linear_sum_assignment(np.where(d <= gate, d, 1e6))
            for i, j in zip(ri.tolist(), cj.tolist()):
                if d[i, j] <= gate:
                    amap[int(p_id[i])] = int(g_id[j])
        res.append(amap)
    return res


def match_events(
    alerts: Sequence[Alert],
    gt_events: Sequence[ConflictEvent],
    assignment: Sequence[Dict[int, int]],
    frames: np.ndarray,
    video_fps: float = 30.0,
    pre_s: float = 2.0,
    post_s: float = 1.0,
    n_cameras: int = 1,
) -> Dict[str, object]:
    """Event-level precision / recall / F1 / lead time (see module docstring)."""
    # alerting frames at which an alert's tracks map to a GT pair
    mapped: List[Dict[Tuple[int, int], List[int]]] = []
    for a in alerts:
        m: Dict[Tuple[int, int], List[int]] = {}
        for s in a.steps:
            gp = assignment[s].get(a.person_tid)
            gv = assignment[s].get(a.vehicle_tid)
            if gp is not None and gv is not None:
                m.setdefault((gp, gv), []).append(int(frames[s]))
        mapped.append(m)
    alert_tp = np.zeros(len(alerts), bool)
    per_event = []
    for e in gt_events:
        lo, hi = e.start - pre_s * video_fps, e.end + post_s * video_fps
        first = None
        for ai, m in enumerate(mapped):
            fr = [f for f in m.get((e.person_id, e.vehicle_id), []) if lo <= f <= hi]
            if fr:
                alert_tp[ai] = True
                first = min(fr) if first is None else min(first, min(fr))
        lead = None if first is None else (e.closest_frame - first) / video_fps
        per_event.append({**e.as_dict(), "detected": first is not None, "first_alert_frame": first, "lead_s": lead})
    n_ev, n_al = len(gt_events), len(alerts)
    det = sum(1 for p in per_event if p["detected"])
    tp_al = int(alert_tp.sum())
    rec = det / n_ev if n_ev else float("nan")
    prec = tp_al / n_al if n_al else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if n_ev and n_al and (prec + rec) > 0 else float("nan")
    leads = np.array([p["lead_s"] for p in per_event if p["detected"]], float)
    hours = (frames[-1] - frames[0] + (frames[1] - frames[0] if len(frames) > 1 else 1)) / video_fps / 3600.0
    return {
        "gt_events": n_ev,
        "alerts": n_al,
        "detected": det,
        "true_alerts": tp_al,
        "false_alarms": n_al - tp_al,
        "recall": rec,
        "precision": prec,
        "f1": f1,
        "lead_s_median": float(np.median(leads)) if len(leads) else float("nan"),
        "lead_s_p10": float(np.percentile(leads, 10)) if len(leads) else float("nan"),
        "detected_before_closest_frac": float(np.mean(leads >= 0)) if len(leads) else float("nan"),
        "false_alarms_per_camera_hour": (n_al - tp_al) / (n_cameras * hours) if hours > 0 else float("nan"),
        "per_event": per_event,
        "alert_matched": alert_tp.tolist(),
    }


def footprint_from_gt(gt: GroundTruth, cls_name: str, frames: Optional[Tuple[int, int]] = None) -> Tuple[float, float]:
    """Mean GT footprint as (length along the heading, width): the longer and the shorter of (sx, sy)."""
    m = gt.cls == CLASS_ID[cls_name]
    if frames:
        m &= (gt.frame >= frames[0]) & (gt.frame < frames[1])
    sxy = gt.scale[m, :2]
    return float(np.mean(sxy.max(axis=1))), float(np.mean(sxy.min(axis=1)))
