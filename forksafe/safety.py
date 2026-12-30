"""Safety conflict rule (design §3.5) and ground-truth conflict events.

A *conflict* between a person P and a vehicle F at frame t holds when all three conditions hold:

1. proximity: the floor distance from P's centre to F's footprint rectangle is <= ``d_alert`` (3.0 m);
2. motion: F's speed is > ``v_min`` (0.3 m/s);
3. time-to-collision: under constant velocities, P reaches F's footprint within ``ttc_max`` (2.0 s).

Fixed definitions (set before any system result was measured):

* positions are floor (x, y) centres; F's footprint is its 3D box (sx by sy) rotated by its yaw
  (GT: annotated yaw; system: class-prior size, heading from the velocity direction);
* velocities are causal finite differences over ``vel_window_s`` (0.5 s): v(t) = (p(t) - p(t - w)) / w;
  no velocity (hence no conflict) if either endpoint is missing;
* TTC is the first time t >= 0 at which P's centre enters F's footprint moving with the relative velocity
  (exact slab ray/rectangle test in F's frame, yaw held constant); 0 if already inside, inf if never;
* each maximal run of consecutive conflict frames of one (person, vehicle) pair is one event;
* the closest approach of an event is the frame of minimum clearance in [start, end + ttc_max].

``vehicle_classes`` defaults to Forklift only, as in the design.

Occupant exclusion (fixed on 2026-12-30, before any system result was computed): a person is an *occupant*
of a vehicle (e.g. its driver) if, summed over the recording, they spend >= ``occupant_min_s`` (3 s) with
their centre inside that vehicle's footprint while the vehicle moves faster than ``v_min`` and their
relative speed is < ``occupant_rel_speed`` (0.2 m/s), i.e. they ride along. Occupant pairs are excluded
from the events; counts before and after the exclusion are both reported.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .gt import CLASS_ID, GroundTruth


@dataclass(frozen=True)
class SafetyRule:
    d_alert: float = 3.0
    v_min: float = 0.3
    ttc_max: float = 2.0
    vel_window_s: float = 0.5
    fps: float = 30.0
    occupant_min_s: float = 3.0
    occupant_rel_speed: float = 0.2

    @property
    def window(self) -> int:
        return max(1, int(round(self.vel_window_s * self.fps)))


@dataclass(frozen=True)
class ConflictEvent:
    person_id: int
    vehicle_id: int
    vehicle_class: str
    start: int  # first conflict frame
    end: int  # last conflict frame (inclusive)
    closest_frame: int
    min_clearance: float  # m
    min_ttc: float  # s

    def as_dict(self) -> dict:
        return asdict(self)


def causal_velocity(xy: np.ndarray, window: int, fps: float) -> np.ndarray:
    """xy (T, ..., 2) with NaN for missing -> velocity (T, ..., 2) by backward difference over ``window`` frames."""
    v = np.full_like(xy, np.nan)
    v[window:] = (xy[window:] - xy[:-window]) * (fps / window)
    return v


def _to_local(d: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], axis=-1)


def clearance_to_box(p: np.ndarray, center: np.ndarray, half: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Distance from points p (..., 2) to yaw-rotated rectangles (centre, half-extents (..., 2)). 0 inside."""
    q = np.abs(_to_local(p - center, yaw))
    return np.linalg.norm(np.clip(q - half, 0.0, None), axis=-1)


def ttc_to_box(p: np.ndarray, v_rel: np.ndarray, center: np.ndarray, half: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """First time >= 0 at which p + v_rel t enters the rectangle (slab test). inf if never, NaN if v is NaN."""
    q = _to_local(p - center, yaw)
    w = _to_local(v_rel, yaw)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-half - q) / w
        t2 = (half - q) / w
    lo = np.minimum(t1, t2)
    hi = np.maximum(t1, t2)
    still = np.abs(w) < 1e-12
    inside_slab = np.abs(q) <= half
    lo = np.where(still, np.where(inside_slab, -np.inf, np.inf), lo)
    hi = np.where(still, np.where(inside_slab, np.inf, -np.inf), hi)
    t_in = lo.max(axis=-1)
    t_out = hi.min(axis=-1)
    hit = t_out >= np.maximum(t_in, 0.0)
    ttc = np.where(hit, np.maximum(t_in, 0.0), np.inf)
    return np.where(np.isnan(v_rel).any(axis=-1), np.nan, ttc)


def conflict_masks(
    person_xy: np.ndarray,
    vehicle_xy: np.ndarray,
    vehicle_half: np.ndarray,
    vehicle_yaw: np.ndarray,
    rule: SafetyRule,
) -> Dict[str, np.ndarray]:
    """Evaluate the rule for all pairs. person_xy (T, P, 2), vehicle_xy/half (T, V, 2), yaw (T, V).

    Returns dict of (T, P, V) arrays: conflict (bool), clearance, ttc, vehicle_speed (T, V).
    """
    w = rule.window
    vp = causal_velocity(person_xy, w, rule.fps)
    vf = causal_velocity(vehicle_xy, w, rule.fps)
    speed_f = np.linalg.norm(vf, axis=-1)  # (T, V)
    P = person_xy[:, :, None, :]
    F = vehicle_xy[:, None, :, :]
    half = vehicle_half[:, None, :, :]
    yaw = vehicle_yaw[:, None, :]
    clear = clearance_to_box(P, F, half, yaw)
    ttc = ttc_to_box(P, vp[:, :, None, :] - vf[:, None, :, :], F, half, yaw)
    with np.errstate(invalid="ignore"):
        conflict = (clear <= rule.d_alert) & (speed_f[:, None, :] > rule.v_min) & (ttc < rule.ttc_max)
        rel = np.linalg.norm(vp[:, :, None, :] - vf[:, None, :, :], axis=-1)
        riding = (clear <= 0.0) & (speed_f[:, None, :] > rule.v_min) & (rel < rule.occupant_rel_speed)
    conflict &= ~np.isnan(clear) & ~np.isnan(ttc)
    occupant = riding.sum(axis=0) >= rule.occupant_min_s * rule.fps  # (P, V)
    return {"conflict": conflict, "clearance": clear, "ttc": ttc, "vehicle_speed": speed_f, "occupant": occupant}


def runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Maximal runs of True in a 1-D bool array as (start, end_inclusive)."""
    m = np.r_[False, mask.astype(bool), False]
    d = np.diff(m.astype(np.int8))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def events_from_masks(
    out: Dict[str, np.ndarray],
    person_ids: Sequence[int],
    vehicle_ids: Sequence[int],
    vehicle_cls: Sequence[str],
    rule: SafetyRule,
    frame_range: Optional[Tuple[int, int]] = None,
) -> List[ConflictEvent]:
    conflict, clear, ttc = out["conflict"], out["clearance"], out["ttc"]
    T = conflict.shape[0]
    lo, hi = frame_range if frame_range else (0, T)
    ext = int(round(rule.ttc_max * rule.fps))
    events: List[ConflictEvent] = []
    pi, vi = np.nonzero(conflict[lo:hi].any(axis=0))
    for p, v in zip(pi.tolist(), vi.tolist()):
        for s, e in runs(conflict[lo:hi, p, v]):
            s, e = s + lo, e + lo
            seg = clear[s : min(T, e + ext + 1), p, v]
            k = int(np.nanargmin(seg))
            events.append(
                ConflictEvent(
                    person_id=int(person_ids[p]),
                    vehicle_id=int(vehicle_ids[v]),
                    vehicle_class=str(vehicle_cls[v]),
                    start=s,
                    end=e,
                    closest_frame=s + k,
                    min_clearance=float(seg[k]),
                    min_ttc=float(np.nanmin(ttc[s : e + 1, p, v])),
                )
            )
    events.sort(key=lambda ev: (ev.start, ev.person_id, ev.vehicle_id))
    return events


def gt_conflict_events(
    gt: GroundTruth,
    rule: SafetyRule = SafetyRule(),
    vehicle_classes: Sequence[str] = ("Forklift",),
    frame_range: Optional[Tuple[int, int]] = None,
    exclude_occupants: bool = True,
) -> Tuple[List[ConflictEvent], Dict[str, float]]:
    """GT conflict events (design §3.5) and summary statistics."""
    pid, _, pxy = gt.tracks([CLASS_ID["Person"]])
    vcls_ids = [CLASS_ID[c] for c in vehicle_classes]
    vid, vcls, vxy = gt.tracks(vcls_ids)
    T, V = gt.num_frames, len(vid)
    half = np.full((T, V, 2), np.nan)
    yaw = np.full((T, V), np.nan)
    m = np.isin(gt.cls, vcls_ids)
    col = np.searchsorted(vid, gt.oid[m])
    half[gt.frame[m], col] = 0.5 * gt.scale[m, :2]
    yaw[gt.frame[m], col] = gt.rot[m, 2]
    from .gt import CLASSES

    out = conflict_masks(pxy, vxy, half, yaw, rule)
    names = [CLASSES[c] for c in vcls]
    events_all = events_from_masks(out, pid, vid, names, rule, frame_range)
    occ_pairs = [(int(pid[p]), int(vid[v])) for p, v in zip(*np.nonzero(out["occupant"]))]
    if exclude_occupants and occ_pairs:
        out["conflict"] = out["conflict"] & ~out["occupant"][None]
    events = events_from_masks(out, pid, vid, names, rule, frame_range) if exclude_occupants else events_all
    lo, hi = frame_range if frame_range else (0, T)
    sp = out["vehicle_speed"][lo:hi]
    stats = {
        "frames": hi - lo,
        "persons": int(len(pid)),
        "vehicles": int(V),
        "vehicle_moving_frac": float(np.nanmean(sp > rule.v_min)) if V else 0.0,
        "vehicle_max_speed": float(np.nanmax(sp)) if V and np.isfinite(sp).any() else 0.0,
        "pair_frames_within_d_alert": int(np.nansum(out["clearance"][lo:hi] <= rule.d_alert)),
        "conflict_frames": int(out["conflict"][lo:hi].sum()),
        "events": len(events),
        "events_before_occupant_rule": len(events_all),
        "occupant_pairs": occ_pairs,
        "events_min_clearance_0": sum(1 for e in events if e.min_clearance <= 0.0),
    }
    return events, stats
