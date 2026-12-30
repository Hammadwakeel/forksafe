import numpy as np

from forksafe.tracker import BEVTracker, TrackerParams

COV = np.diag([0.05**2, 0.05**2])


def run(tracker, frames):
    """frames: list of lists of (xy, cls, score). Returns list of {tid: xy} per step."""
    out = []
    for dets in frames:
        if dets:
            xy = np.array([d[0] for d in dets], float)
            cls = np.array([d[1] for d in dets])
            sc = np.array([d[2] for d in dets], float)
        else:
            xy, cls, sc = np.zeros((0, 2)), np.zeros(0, int), np.zeros(0)
        ids, _, txy = tracker.step(xy, np.repeat(COV[None], len(xy), 0), cls, sc)
        out.append(dict(zip(ids.tolist(), map(tuple, txy))))
    return out


def straight(p0, v, n, dt=0.1, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)[:, None] * dt
    return np.asarray(p0) + t * np.asarray(v) + noise * rng.standard_normal((n, 2))


def test_single_object_keeps_one_id_and_learns_velocity():
    trk = BEVTracker(TrackerParams())
    path = straight([0, 0], [1.2, -0.4], 60, noise=0.03)
    out = run(trk, [[(p, 0, 0.9)] for p in path])
    ids = {i for o in out for i in o}
    assert len(ids) == 1
    assert out[0] == {} and out[1] == {} and len(out[2]) == 1  # confirmed after n_init = 3 updates
    (v,) = trk.velocities().values()
    assert np.linalg.norm(v - [1.2, -0.4]) < 0.15


def test_two_parallel_walkers_no_switch():
    trk = BEVTracker(TrackerParams())
    a = straight([0, 0], [1.0, 0], 80, noise=0.03, seed=1)
    b = straight([0, 1.6], [1.0, 0], 80, noise=0.03, seed=2)
    out = run(trk, [[(p, 0, 0.9), (q, 0, 0.9)] for p, q in zip(a, b)])
    first = {tid: xy for tid, xy in out[5].items()}
    lane = {tid: round(xy[1]) for tid, xy in first.items()}
    for o in out[5:]:
        assert set(o) == set(first)
        for tid, xy in o.items():
            assert round(xy[1]) == lane[tid]


def test_occlusion_gap_keeps_id_and_oru_fixes_velocity():
    p = TrackerParams(max_age_s=2.0, ocr=True, oru=True)
    trk = BEVTracker(p)
    path = straight([0, 0], [1.0, 0.0], 60)
    # walk straight, then turn while unseen for 1 s, re-appear on the new heading
    turn = path[30] + straight([0, 0], [0.0, 1.0], 30)
    frames = [[(q, 0, 0.9)] for q in path[:30]] + [[] for _ in range(10)] + [[(q, 0, 0.9)] for q in turn[10:]]
    out = run(trk, frames)
    ids = {i for o in out for i in o}
    assert len(ids) == 1
    (v,) = trk.velocities().values()
    assert np.linalg.norm(v - [0.0, 1.0]) < 0.25


def test_spurious_single_detection_never_output():
    trk = BEVTracker(TrackerParams(n_init=3))
    path = straight([0, 0], [1.0, 0], 20)
    frames = [[(q, 0, 0.9)] for q in path]
    frames[10] = frames[10] + [((10.0, 10.0), 0, 0.9)]
    out = run(trk, frames)
    assert all(np.hypot(*(np.array(xy) - [10, 10])) > 1 for o in out for xy in o.values())


def test_low_score_keeps_track_alive_but_does_not_start_one():
    trk = BEVTracker(TrackerParams(high_score=0.5, low_score=0.1, max_age_s=0.3))
    path = straight([0, 0], [1.0, 0], 40)
    frames = [[(q, 0, 0.9)] for q in path[:10]] + [[(q, 0, 0.2)] for q in path[10:]]
    frames[20] = frames[20] + [((5.0, 5.0), 0, 0.2)]
    out = run(trk, frames)
    ids = {i for o in out for i in o}
    assert len(ids) == 1 and len(out[-1]) == 1  # alive through 3 s of low-score clusters


def test_single_stage_ignores_low_scores():
    trk = BEVTracker(TrackerParams(two_stage=False, low_score=0.5, max_age_s=0.3))
    path = straight([0, 0], [1.0, 0], 40)
    out = run(trk, [[(q, 0, 0.9)] for q in path[:10]] + [[(q, 0, 0.2)] for q in path[10:]])
    assert out[-1] == {}


def test_class_aware_matching():
    trk = BEVTracker(TrackerParams())
    path = straight([0, 0], [0.5, 0], 30)
    out = run(trk, [[(q, 0, 0.9), (q + [0.1, 0], 1, 0.9)] for q in path])
    assert len(out[-1]) == 2
    assert len({i for o in out for i in o}) == 2


def test_iou_tracker_and_naive_merge():
    from forksafe.association import Detections
    from forksafe.baseline import BaselineParams, IoUTracker, iou_matrix

    a = np.array([[0, 0, 10, 10.0]])
    assert abs(iou_matrix(a, np.array([[5, 0, 15, 10.0]]))[0, 0] - 1 / 3) < 1e-9
    trk = IoUTracker(BaselineParams(n_init=2))
    outs = [trk.step(Detections(a + [k, 0, k, 0], np.zeros(1, int), np.ones(1))) for k in range(5)]
    assert outs[0] == [] and len(outs[1]) == 1 and {o[0][0] for o in outs[1:]} == {1}
