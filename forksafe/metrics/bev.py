"""Bird's-eye-view multi-object tracking metrics with a metric distance threshold.

Implements HOTA (DetA, AssA, LocA), Identity (IDF1, IDP, IDR) and CLEAR (MOTA, MOTP, IDSW, Frag) following
the TrackEval reference algorithms (Luiten et al., IJCV 2021; Ristani et al. 2016; Bernardin & Stiefelhagen
2008), with the similarity between a GT object and a predicted track defined on the floor plane:

    sim = max(0, 1 - d / tau),   d = Euclidean floor distance (m),   tau = 1.0 m (design §3.4).

HOTA averages over localisation thresholds alpha in {0.05, ..., 0.95} (a match at alpha needs d <= (1 - alpha) tau).
Identity and CLEAR use a single hard match threshold d <= ``match_dist`` (default 1.0 m).
``tests/test_metrics_bev.py`` checks these against the TrackEval package on random sequences.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

EPS = np.finfo("float").eps
ALPHAS = np.arange(0.05, 0.99, 0.05)


@dataclass
class Sequence2D:
    """Per-frame ids and floor positions of GT objects and predicted tracks."""

    gt_ids: List[np.ndarray]  # each (G_t,) int
    gt_xy: List[np.ndarray]  # each (G_t, 2)
    pr_ids: List[np.ndarray]  # each (P_t,) int
    pr_xy: List[np.ndarray]  # each (P_t, 2)


def _relabel(ids_per_frame: Sequence[np.ndarray]) -> tuple[List[np.ndarray], int]:
    allids = np.unique(np.concatenate([np.asarray(i, dtype=np.int64) for i in ids_per_frame] + [np.zeros(0, int)]))
    lut = {int(v): k for k, v in enumerate(allids)}
    return [np.array([lut[int(v)] for v in ids], dtype=np.int64) for ids in ids_per_frame], len(allids)


def _dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 2)
    return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)


def similarities(seq: Sequence2D, tau: float) -> List[np.ndarray]:
    return [np.clip(1.0 - _dist(g, p) / tau, 0.0, None) for g, p in zip(seq.gt_xy, seq.pr_xy)]


def hota(seq: Sequence2D, tau: float = 1.0) -> Dict[str, float]:
    gt_ids, n_gt = _relabel(seq.gt_ids)
    pr_ids, n_pr = _relabel(seq.pr_ids)
    sims = similarities(seq, tau)
    na = len(ALPHAS)
    n_gt_det = sum(len(g) for g in gt_ids)
    n_pr_det = sum(len(p) for p in pr_ids)
    res = {k: np.zeros(na) for k in ("TP", "FN", "FP", "LocA_sum")}
    if n_pr_det == 0 or n_gt_det == 0:
        out = {"HOTA": 0.0, "DetA": 0.0, "AssA": 0.0, "LocA": 1.0, "DetRe": 0.0, "DetPr": 0.0}
        return out
    potential = np.zeros((n_gt, n_pr))
    gt_count = np.zeros((n_gt, 1))
    pr_count = np.zeros((1, n_pr))
    for g, p, s in zip(gt_ids, pr_ids, sims):
        if len(g) and len(p):
            denom = s.sum(0)[None, :] + s.sum(1)[:, None] - s
            sim_iou = np.zeros_like(s)
            mask = denom > EPS
            sim_iou[mask] = s[mask] / denom[mask]
            potential[g[:, None], p[None, :]] += sim_iou
        gt_count[g] += 1
        pr_count[0, p] += 1
    global_align = potential / (gt_count + pr_count - potential)
    matches = [np.zeros((n_gt, n_pr)) for _ in ALPHAS]
    for g, p, s in zip(gt_ids, pr_ids, sims):
        if len(g) == 0 or len(p) == 0:
            res["FN"] += len(g)
            res["FP"] += len(p)
            continue
        score = global_align[g[:, None], p[None, :]] * s
        r, c = linear_sum_assignment(-score)
        for a, alpha in enumerate(ALPHAS):
            ok = s[r, c] >= alpha - EPS
            rr, cc = r[ok], c[ok]
            n = len(rr)
            res["TP"][a] += n
            res["FN"][a] += len(g) - n
            res["FP"][a] += len(p) - n
            if n:
                res["LocA_sum"][a] += s[rr, cc].sum()
                matches[a][g[rr], p[cc]] += 1
    assa = np.zeros(na)
    for a in range(na):
        m = matches[a]
        ass = m / np.maximum(1, gt_count + pr_count - m)
        assa[a] = (m * ass).sum() / max(1.0, res["TP"][a])
    tp, fn, fp = res["TP"], res["FN"], res["FP"]
    deta = tp / np.maximum(1, tp + fn + fp)
    h = np.sqrt(deta * assa)
    loca = np.maximum(EPS, res["LocA_sum"]) / np.maximum(EPS, tp)
    return {
        "HOTA": float(h.mean()),
        "DetA": float(deta.mean()),
        "AssA": float(assa.mean()),
        "LocA": float(loca.mean()),
        "DetRe": float((tp / np.maximum(1, tp + fn)).mean()),
        "DetPr": float((tp / np.maximum(1, tp + fp)).mean()),
        "HOTA(0)": float(h[0]),
    }


def identity(seq: Sequence2D, match_dist: float = 1.0) -> Dict[str, float]:
    gt_ids, n_gt = _relabel(seq.gt_ids)
    pr_ids, n_pr = _relabel(seq.pr_ids)
    n_gt_det = sum(len(g) for g in gt_ids)
    n_pr_det = sum(len(p) for p in pr_ids)
    if n_gt_det == 0 or n_pr_det == 0:
        return {"IDF1": 0.0, "IDP": 0.0, "IDR": 0.0, "IDTP": 0, "IDFN": n_gt_det, "IDFP": n_pr_det}
    potential = np.zeros((n_gt, n_pr))
    gt_count = np.zeros(n_gt)
    pr_count = np.zeros(n_pr)
    for g, p, gx, px in zip(gt_ids, pr_ids, seq.gt_xy, seq.pr_xy):
        if len(g) and len(p):
            ok = _dist(gx, px) <= match_dist + EPS
            mr, mc = np.nonzero(ok)
            potential[g[mr], p[mc]] += 1
        gt_count[g] += 1
        pr_count[p] += 1
    fp_mat = np.zeros((n_gt + n_pr, n_gt + n_pr))
    fn_mat = np.zeros((n_gt + n_pr, n_gt + n_pr))
    fp_mat[n_gt:, :n_pr] = 1e10
    fn_mat[:n_gt, n_pr:] = 1e10
    for i in range(n_gt):
        fn_mat[i, :n_pr] = gt_count[i]
        fn_mat[i, n_pr + i] = gt_count[i]
    for j in range(n_pr):
        fp_mat[:n_gt, j] = pr_count[j]
        fp_mat[j + n_gt, j] = pr_count[j]
    fn_mat[:n_gt, :n_pr] -= potential
    fp_mat[:n_gt, :n_pr] -= potential
    r, c = linear_sum_assignment(fn_mat + fp_mat)
    idfn = fn_mat[r, c].sum().astype(int)
    idfp = fp_mat[r, c].sum().astype(int)
    idtp = int(gt_count.sum() - idfn)
    return {
        "IDF1": idtp / max(1.0, idtp + 0.5 * idfp + 0.5 * idfn),
        "IDP": idtp / max(1.0, idtp + idfp),
        "IDR": idtp / max(1.0, idtp + idfn),
        "IDTP": idtp,
        "IDFN": int(idfn),
        "IDFP": int(idfp),
    }


def clear(seq: Sequence2D, match_dist: float = 1.0) -> Dict[str, float]:
    """CLEAR MOT with TrackEval's matching (previous-timestep bonus, then maximum similarity)."""
    gt_ids, n_gt = _relabel(seq.gt_ids)
    pr_ids, _ = _relabel(seq.pr_ids)
    n_gt_det = sum(len(g) for g in gt_ids)
    n_pr_det = sum(len(p) for p in pr_ids)
    tp = fn = fp = idsw = 0
    motp_sum = 0.0
    prev_tr = np.full(n_gt, np.nan)  # last tracker id each GT was matched to
    prev_step_tr = np.full(n_gt, np.nan)  # tracker id matched at the previous processed timestep
    gt_count = np.zeros(n_gt)
    gt_matched = np.zeros(n_gt)
    frag_starts = np.zeros(n_gt)
    for g, p, gx, px in zip(gt_ids, pr_ids, seq.gt_xy, seq.pr_xy):
        if len(g) == 0:
            fp += len(p)
            continue
        if len(p) == 0:
            fn += len(g)
            gt_count[g] += 1
            continue
        d = _dist(gx, px)
        sim = np.clip(1.0 - d / (2 * match_dist), 0.0, None)  # >= 0.5  <=>  d <= match_dist
        score = 1000.0 * (p[None, :] == prev_step_tr[g][:, None]) + sim
        score[sim < 0.5 - EPS] = 0.0
        r, c = linear_sum_assignment(-score)
        ok = score[r, c] > EPS
        r, c = r[ok], c[ok]
        mg, mp = g[r], p[c]
        prev = prev_tr[mg]
        idsw += int(((~np.isnan(prev)) & (mp != prev)).sum())
        gt_count[g] += 1
        gt_matched[mg] += 1
        not_prev = np.isnan(prev_step_tr)
        prev_tr[mg] = mp
        prev_step_tr[:] = np.nan
        prev_step_tr[mg] = mp
        frag_starts += not_prev & ~np.isnan(prev_step_tr)
        n = len(mg)
        tp += n
        fn += len(g) - n
        fp += len(p) - n
        motp_sum += float(d[r, c].sum())
    seen = gt_count > 0
    ratio = gt_matched[seen] / gt_count[seen]
    return {
        "MOTA": float((tp - fp - idsw) / max(1, n_gt_det)),
        "MOTP_m": motp_sum / max(1, tp),  # mean matched floor distance (m)
        "IDSW": int(idsw),
        "Frag": int((frag_starts[frag_starts > 0] - 1).sum()),
        "CLR_TP": int(tp),
        "CLR_FN": int(fn),
        "CLR_FP": int(fp),
        "MT": int((ratio > 0.8).sum()),
        "ML": int((ratio < 0.2).sum()),
        "num_gt_dets": int(n_gt_det),
        "num_pr_dets": int(n_pr_det),
    }


def evaluate(seq: Sequence2D, tau: float = 1.0, match_dist: float = 1.0) -> Dict[str, float]:
    out: Dict[str, float] = {}
    out.update(hota(seq, tau))
    out.update(identity(seq, match_dist))
    out.update(clear(seq, match_dist))
    return out
