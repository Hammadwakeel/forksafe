"""Global bird's-eye-view tracker (design §3.4).

Input per step: the frame's BEV clusters (``association.associate_frame``) with floor position, covariance,
class and score. Each object is a constant-velocity Kalman filter on (x, y, vx, vy) with white-noise
acceleration (class-specific ``accel_sigma``) and the cluster covariance as measurement noise.

Per step:

1. predict all tracks to the current time;
2. stage 1 (ByteTrack): clusters with score >= ``high_score`` are matched to all tracks of the same class;
   cost = squared Mahalanobis distance of the innovation, gated by ``gate_chi2`` and the Euclidean radius
   ``max_dist`` of the class; Hungarian;
3. stage 2 (ByteTrack): clusters with ``low_score`` <= score < ``high_score`` are matched to the remaining
   confirmed tracks the same way;
4. stage 3 (OC-SORT observation-centric recovery, OCR): remaining tracks are matched to remaining
   high-score clusters by the Euclidean distance between the cluster and the track's *last observation*
   (gate ``ocr_dist``), which recovers tracks whose prediction drifted during an occlusion;
5. matched tracks are updated; a track re-found after a gap gets the OC-SORT observation-centric re-update
   (ORU): its filter is rolled back to the last observation and re-run through a virtual trajectory linearly
   interpolated between that observation and the new one, which removes the error accumulated by blind
   prediction;
6. unmatched high-score clusters start tentative tracks; a tentative track is confirmed after ``n_init``
   consecutive updates and deleted at its first miss; confirmed tracks are deleted after ``max_age`` s
   without an update.

Output: confirmed tracks updated in this step (optionally also those coasting for <= ``coast_s``).
No appearance bank yet (the design's ReID re-identification after long gaps is a later component).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .association import maha2

BIG = 1e9


@dataclass(frozen=True)
class TrackerParams:
    dt: float = 0.1  # s between steps (detector at 10 FPS)
    accel_sigma: Mapping[int, float] = field(
        default_factory=lambda: {0: 2.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 2.0, 5: 1.0}
    )  # m/s^2
    meas_floor_sigma: float = 0.05  # m, added to every measurement covariance
    init_vel_sigma: float = 1.5  # m/s
    high_score: float = 0.5
    low_score: float = 0.1
    gate_chi2: float = 13.8  # chi-square 2 dof, 99.9 %
    max_dist: Mapping[int, float] = field(default_factory=lambda: {0: 1.5, 1: 3.0, 2: 2.0, 3: 1.5, 4: 1.5, 5: 2.5})
    ocr: bool = True
    ocr_dist: float = 1.0  # m
    oru: bool = True
    two_stage: bool = True
    n_init: int = 3
    max_age_s: float = 2.0
    coast_s: float = 0.0


@dataclass
class Track:
    tid: int
    cls: int
    x: np.ndarray  # (4,) state
    P: np.ndarray  # (4, 4)
    score: float
    hits: int = 1
    age: int = 1
    misses: int = 0  # steps since the last update
    confirmed: bool = False
    last_obs: Tuple[int, np.ndarray, np.ndarray] = None  # (step, xy, R)
    x_at_obs: np.ndarray = None  # posterior state and covariance right after the last update
    P_at_obs: np.ndarray = None


def _F(dt: float) -> np.ndarray:
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    return F


def _Q(dt: float, sa: float) -> np.ndarray:
    q = np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]]) * sa**2
    Q = np.zeros((4, 4))
    Q[np.ix_([0, 2], [0, 2])] = q
    Q[np.ix_([1, 3], [1, 3])] = q
    return Q


H = np.eye(2, 4)


def kf_predict(x: np.ndarray, P: np.ndarray, F: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return F @ x, F @ P @ F.T + Q


def kf_update(x: np.ndarray, P: np.ndarray, z: np.ndarray, R: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    S = H @ P @ H.T + R
    K = np.linalg.solve(S, H @ P).T
    x = x + K @ (z - H @ x)
    IKH = np.eye(4) - K @ H
    P = IKH @ P @ IKH.T + K @ R @ K.T  # Joseph form
    return x, P


class BEVTracker:
    def __init__(self, params: TrackerParams = TrackerParams()):
        self.p = params
        self.tracks: List[Track] = []
        self.step_idx = -1
        self._next_id = 1
        self._F = _F(params.dt)

    # ------------------------------------------------------------------ helpers
    def _Qc(self, cls: int, dt: Optional[float] = None) -> np.ndarray:
        return _Q(self.p.dt if dt is None else dt, self.p.accel_sigma[cls])

    def _R(self, cov: np.ndarray) -> np.ndarray:
        return np.asarray(cov, dtype=np.float64) + self.p.meas_floor_sigma**2 * np.eye(2)

    def _new_track(self, xy, cov, cls, score) -> Track:
        R = self._R(cov)
        P = np.zeros((4, 4))
        P[:2, :2] = R
        P[2, 2] = P[3, 3] = self.p.init_vel_sigma**2
        x = np.r_[xy, 0.0, 0.0]
        t = Track(self._next_id, int(cls), x, P, float(score), confirmed=self.p.n_init <= 1)
        t.last_obs = (self.step_idx, np.asarray(xy, float).copy(), R)
        t.x_at_obs, t.P_at_obs = x.copy(), P.copy()
        self._next_id += 1
        return t

    def _cost(self, tracks: Sequence[Track], xy: np.ndarray, cov: np.ndarray, cls: np.ndarray) -> np.ndarray:
        if not tracks or not len(xy):
            return np.full((len(tracks), len(xy)), BIG)
        tx = np.array([t.x[:2] for t in tracks])
        tP = np.array([t.P[:2, :2] for t in tracks])
        R = cov + self.p.meas_floor_sigma**2 * np.eye(2)
        d2, e = maha2(tx, tP, xy, R)
        tc = np.array([t.cls for t in tracks])
        gd = np.array([self.p.max_dist[c] for c in tc])
        ok = (tc[:, None] == cls[None, :]) & (e <= gd[:, None]) & (d2 <= self.p.gate_chi2)
        return np.where(ok, d2, BIG)

    @staticmethod
    def _assign(C: np.ndarray) -> List[Tuple[int, int]]:
        if C.size == 0:
            return []
        ri, cj = linear_sum_assignment(C)
        return [(i, j) for i, j in zip(ri.tolist(), cj.tolist()) if C[i, j] < BIG]

    def _update(self, t: Track, xy: np.ndarray, cov: np.ndarray, score: float) -> None:
        R = self._R(cov)
        if self.p.oru and t.misses > 0 and t.last_obs is not None:
            # Observation-centric re-update: roll back to the last observation and re-filter along a virtual
            # straight-line trajectory to the new observation.
            k0, z0, R0 = t.last_obs
            gap = self.step_idx - k0
            x, P = t.x_at_obs.copy(), t.P_at_obs.copy()
            Q = self._Qc(t.cls)
            for k in range(1, gap):
                x, P = kf_predict(x, P, self._F, Q)
                a = k / gap
                x, P = kf_update(x, P, (1 - a) * z0 + a * xy, (1 - a) * R0 + a * R)
            x, P = kf_predict(x, P, self._F, Q)
            t.x, t.P = x, P
        t.x, t.P = kf_update(t.x, t.P, xy, R)
        t.last_obs = (self.step_idx, np.asarray(xy, float).copy(), R)
        t.x_at_obs, t.P_at_obs = t.x.copy(), t.P.copy()
        t.score = float(score)
        t.misses = 0
        t.hits += 1
        if not t.confirmed and t.hits >= self.p.n_init:
            t.confirmed = True

    # ------------------------------------------------------------------ main
    def step(
        self, xy: np.ndarray, cov: np.ndarray, cls: np.ndarray, score: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One time step. Returns (track ids, classes, floor xy) of the output tracks."""
        p = self.p
        self.step_idx += 1
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        cov = np.asarray(cov, dtype=np.float64).reshape(-1, 2, 2)
        cls = np.asarray(cls).reshape(-1)
        score = np.asarray(score, dtype=np.float64).reshape(-1)
        for t in self.tracks:
            t.x, t.P = kf_predict(t.x, t.P, self._F, self._Qc(t.cls))
            t.age += 1

        hi = np.flatnonzero(score >= (p.high_score if p.two_stage else p.low_score))
        lo = np.flatnonzero((score >= p.low_score) & (score < p.high_score)) if p.two_stage else np.zeros(0, int)
        free_t = list(range(len(self.tracks)))
        matched: Dict[int, int] = {}

        # stage 1: high-score clusters vs all tracks
        C = self._cost([self.tracks[i] for i in free_t], xy[hi], cov[hi], cls[hi])
        for a, b in self._assign(C):
            matched[free_t[a]] = int(hi[b])
        free_t = [i for i in free_t if i not in matched]
        used = set(matched.values())
        hi_free = np.array([j for j in hi if j not in used], dtype=int)

        # stage 2: low-score clusters vs remaining confirmed tracks
        if len(lo):
            cand = [i for i in free_t if self.tracks[i].confirmed]
            C = self._cost([self.tracks[i] for i in cand], xy[lo], cov[lo], cls[lo])
            for a, b in self._assign(C):
                matched[cand[a]] = int(lo[b])
            free_t = [i for i in free_t if i not in matched]

        # stage 3: OCR, last observation vs remaining high-score clusters
        if p.ocr and len(hi_free) and free_t:
            C = np.full((len(free_t), len(hi_free)), BIG)
            for a, i in enumerate(free_t):
                t = self.tracks[i]
                for b, j in enumerate(hi_free):
                    if cls[j] == t.cls:
                        d = float(np.hypot(*(xy[j] - t.last_obs[1])))
                        if d <= p.ocr_dist:
                            C[a, b] = d
            for a, b in self._assign(C):
                matched[free_t[a]] = int(hi_free[b])
            free_t = [i for i in free_t if i not in matched]
            used = set(matched.values())
            hi_free = np.array([j for j in hi_free if j not in used], dtype=int)

        for i, j in matched.items():
            self._update(self.tracks[i], xy[j], cov[j], score[j])
        max_miss = int(round(p.max_age_s / p.dt))
        keep: List[Track] = []
        for i, t in enumerate(self.tracks):
            if i not in matched:
                t.misses += 1
                if not t.confirmed or t.misses > max_miss:
                    continue
            keep.append(t)
        self.tracks = keep
        for j in hi_free.tolist():
            self.tracks.append(self._new_track(xy[j], cov[j], cls[j], score[j]))

        coast = int(round(p.coast_s / p.dt))
        out = [t for t in self.tracks if t.confirmed and t.misses <= coast]
        if not out:
            return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2))
        return (
            np.array([t.tid for t in out]),
            np.array([t.cls for t in out]),
            np.array([t.x[:2] for t in out]),
        )

    def velocities(self) -> Dict[int, np.ndarray]:
        return {t.tid: t.x[2:].copy() for t in self.tracks}
