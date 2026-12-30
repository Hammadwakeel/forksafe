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


@dataclass
class PairConflicts:
    """Conflict steps of every (person track, vehicle track) pair with at least one conflict step."""

    pairs: List[Tuple[int, int, int, np.ndarray]]  # (person tid, vehicle tid, first step, bool conflict per step)
    stats: Dict[str, float]


def pair_conflicts(
    out: TrackingOutput,
    rule: SafetyRule,
    footprint: Mapping[int, Tuple[float, float]],
    vehicle_classes: Sequence[str] = ("Forklift",),
    exclude_occupants: bool = True,
) -> PairConflicts:
    """Evaluate the conflict rule on tracks, vehicle by vehicle over its lifetime (memory ~ lifetime x persons).

    ``rule.fps`` must be the tracker rate (steps per second).
    """
    pid, pxy = dense_tracks(out, [CLASS_ID["Person"]])
    stats: Dict[str, float] = {"person_tracks": len(pid), "vehicle_tracks": 0, "occupant_pairs": 0, "conflict_steps": 0}
    pairs: List[Tuple[int, int, int, np.ndarray]] = []
    if not len(pid):
        return PairConflicts(pairs, stats)
    p_alive = np.isfinite(pxy[..., 0])
    w = rule.window
    for c_name in vehicle_classes:
        c = CLASS_ID[c_name]
        vid, vxy = dense_tracks(out, [c])
        stats["vehicle_tracks"] += len(vid)
        half_c = 0.5 * np.asarray(footprint[c], float)
        for v in range(len(vid)):
            alive = np.flatnonzero(np.isfinite(vxy[:, v, 0]))
            if len(alive) <= w:
                continue
            t0, t1 = int(alive[0]), int(alive[-1]) + 1
            persons = np.flatnonzero(p_alive[t0:t1].any(axis=0))
            if not len(persons):
                continue
            vx = vxy[t0:t1, v : v + 1]
            # coarse prefilter: persons that ever come within d_alert + footprint diagonal of the vehicle
            d = np.linalg.norm(pxy[t0:t1, persons] - vx, axis=2)
            near = persons[np.nanmin(np.where(np.isfinite(d), d, np.inf), axis=0) <= rule.d_alert + np.hypot(*half_c)]
            if not len(near):
                continue
            yaw = heading_from_velocity(causal_velocity(vx, w, rule.fps), rule.v_min)
            half = np.broadcast_to(half_c, vx.shape)
            m = conflict_masks(pxy[t0:t1, near], vx, half, yaw, rule)
            conflict = m["conflict"][:, :, 0]
            if exclude_occupants:
                occ = m["occupant"][:, 0]
                stats["occupant_pairs"] += int(occ.sum())
                conflict = conflict & ~occ[None]
            for j in np.flatnonzero(conflict.any(axis=0)):
                stats["conflict_steps"] += int(conflict[:, j].sum())
                pairs.append((int(pid[near[j]]), int(vid[v]), t0, conflict[:, j].copy()))
    return PairConflicts(pairs, stats)


def alerts_from_conflicts(pc: PairConflicts, frames: np.ndarray, k: int, n: int) -> List[Alert]:
    alerts: List[Alert] = []
    for p, v, t0, conf in pc.pairs:
        for s, e in runs(hysteresis(conf, k, n)):
            s, e = s + t0, e + t0
            alerts.append(Alert(p, v, int(frames[s]), int(frames[e]), tuple(range(s, e + 1))))
    alerts.sort(key=lambda a: (a.start, a.person_tid, a.vehicle_tid))
    return alerts


def system_alerts(
    out: TrackingOutput,
    rule: SafetyRule,
    footprint: Mapping[int, Tuple[float, float]],
    k: int,
    n: int,
    vehicle_classes: Sequence[str] = ("Forklift",),
    exclude_occupants: bool = True,
) -> Tuple[List[Alert], Dict[str, float]]:
    """Alerts from tracks (``pair_conflicts`` + k-of-n hysteresis). ``rule.fps`` = tracker rate."""
    pc = pair_conflicts(out, rule, footprint, vehicle_classes, exclude_occupants)
    alerts = alerts_from_conflicts(pc, out.frames, k, n)
    return alerts, {**pc.stats, "alerts": len(alerts)}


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
