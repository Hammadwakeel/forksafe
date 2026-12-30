import numpy as np
import pytest

from forksafe.metrics import Sequence2D, evaluate


def _seq(T=50, n=4, noise=0.0, swap_at=None, drop=0.0, seed=0):
    rng = np.random.default_rng(seed)
    start = rng.uniform(0, 20, (n, 2))
    vel = rng.uniform(-0.2, 0.2, (n, 2))
    gi, gx, pi, px = [], [], [], []
    for t in range(T):
        pos = start + t * vel
        ids = np.arange(n)
        gi.append(ids)
        gx.append(pos)
        pid = ids + 100
        if swap_at is not None and t >= swap_at:
            pid = pid.copy()
            pid[[0, 1]] = pid[[1, 0]]
        keep = rng.uniform(size=n) >= drop
        pi.append(pid[keep])
        px.append(pos[keep] + rng.normal(0, noise, (keep.sum(), 2)))
    return Sequence2D(gi, gx, pi, px)


def test_perfect_tracking():
    r = evaluate(_seq())
    assert r["HOTA"] == pytest.approx(1.0)
    assert r["IDF1"] == pytest.approx(1.0)
    assert r["MOTA"] == pytest.approx(1.0)
    assert r["IDSW"] == 0


def test_id_swap_lowers_association_not_detection():
    r = evaluate(_seq(swap_at=25))
    assert r["DetA"] == pytest.approx(1.0)
    assert r["AssA"] < 1.0
    assert r["IDSW"] == 2
    assert r["IDF1"] == pytest.approx(0.75, abs=0.02)


def test_one_metre_threshold():
    s = _seq(n=1)
    s.pr_xy = [p + [0.9, 0.0] for p in s.pr_xy]  # 0.9 m off: matched for IDF1/CLEAR, HOTA LocA ~ 0.1
    r = evaluate(s)
    assert r["IDF1"] == pytest.approx(1.0)
    assert r["HOTA"] < 0.4
    s.pr_xy = [p + [0.2, 0.0] for p in s.pr_xy]  # 1.1 m off: unmatched
    r = evaluate(s)
    assert r["IDF1"] == 0.0 and r["HOTA"] == 0.0


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_matches_trackeval(seed):
    te = pytest.importorskip("trackeval.metrics")
    s = _seq(T=60, n=6, noise=0.35, swap_at=30, drop=0.15, seed=seed)
    rng = np.random.default_rng(seed + 10)
    for t in range(len(s.pr_ids)):  # add false positives with fresh ids
        k = rng.integers(0, 3)
        s.pr_ids[t] = np.r_[s.pr_ids[t], 1000 + t * 10 + np.arange(k)]
        s.pr_xy[t] = np.r_[s.pr_xy[t], rng.uniform(0, 20, (k, 2))]
    ours = evaluate(s, tau=1.0, match_dist=1.0)

    def data(tau):
        gid = np.unique(np.concatenate(s.gt_ids))
        pid = np.unique(np.concatenate(s.pr_ids))
        gmap = {v: i for i, v in enumerate(gid)}
        pmap = {v: i for i, v in enumerate(pid)}
        sims = []
        for g, p in zip(s.gt_xy, s.pr_xy):
            d = np.linalg.norm(g[:, None] - p[None], axis=2)
            sims.append(np.clip(1 - d / tau, 0, None))
        return {
            "num_timesteps": len(s.gt_ids),
            "num_gt_ids": len(gid),
            "num_tracker_ids": len(pid),
            "num_gt_dets": sum(len(g) for g in s.gt_ids),
            "num_tracker_dets": sum(len(p) for p in s.pr_ids),
            "gt_ids": [np.array([gmap[v] for v in g]) for g in s.gt_ids],
            "tracker_ids": [np.array([pmap[v] for v in p]) for p in s.pr_ids],
            "similarity_scores": sims,
        }

    h = te.HOTA().eval_sequence(data(1.0))
    assert ours["HOTA"] == pytest.approx(float(np.mean(h["HOTA"])), abs=1e-9)
    assert ours["DetA"] == pytest.approx(float(np.mean(h["DetA"])), abs=1e-9)
    assert ours["AssA"] == pytest.approx(float(np.mean(h["AssA"])), abs=1e-9)
    # TrackEval Identity/CLEAR match at similarity >= 0.5; tau = 2 m makes that d <= 1 m.
    i = te.Identity().eval_sequence(data(2.0))
    assert ours["IDF1"] == pytest.approx(float(i["IDF1"]), abs=1e-9)
    c = te.CLEAR().eval_sequence(data(2.0))
    assert ours["MOTA"] == pytest.approx(float(c["MOTA"]), abs=1e-9)
    assert ours["IDSW"] == int(c["IDSW"])
    assert ours["Frag"] == int(c["Frag"])
    assert ours["MT"] == int(c["MT"]) and ours["ML"] == int(c["ML"])
