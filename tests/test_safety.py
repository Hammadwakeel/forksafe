import numpy as np

from forksafe.safety import SafetyRule, clearance_to_box, conflict_masks, events_from_masks, runs, ttc_to_box

RULE = SafetyRule()


def _simulate(person_xy, vehicle_xy, half=(0.6, 1.15), yaw=0.0):
    T = len(person_xy)
    out = conflict_masks(
        np.asarray(person_xy, float)[:, None, :],
        np.asarray(vehicle_xy, float)[:, None, :],
        np.tile(np.asarray(half, float), (T, 1, 1)),
        np.full((T, 1), yaw),
        RULE,
    )
    return out, events_from_masks(out, [1], [100], ["Forklift"], RULE)


def test_ttc_slab_matches_brute_force():
    rng = np.random.default_rng(0)
    half = np.array([0.6, 1.15])
    for _ in range(300):
        p = rng.uniform(-6, 6, 2)
        v = rng.uniform(-3, 3, 2)
        yaw = rng.uniform(-np.pi, np.pi)
        ttc = ttc_to_box(p, v, np.zeros(2), half, np.array(yaw))
        ts = np.linspace(0, 10, 20001)
        d = clearance_to_box(p[None] + ts[:, None] * v[None], np.zeros(2), half, np.full(len(ts), yaw))
        hit = np.flatnonzero(d <= 0)
        if len(hit) == 0:
            assert ttc > 9.99 or not np.isfinite(ttc)
        else:
            assert abs(float(ttc) - ts[hit[0]]) < 1e-3


def test_head_on_approach_is_one_event():
    fps = 30
    t = np.arange(0, 10, 1 / fps)
    forklift = np.c_[np.zeros_like(t), -8 + 1.5 * t]  # drives +y at 1.5 m/s
    person = np.c_[np.zeros_like(t), np.full_like(t, 4.0)]  # stands in its path
    out, ev = _simulate(person, forklift)
    assert len(ev) == 1
    e = ev[0]
    # conflict starts when clearance <= 3 m (TTC < 2 s holds earlier): front at y = -8 + 1.5 t + 1.15
    t_start = (4.0 - 3.0 - 1.15 + 8) / 1.5
    assert abs(e.start / fps - t_start) < 2 / fps
    assert e.min_clearance == 0.0 and e.min_ttc == 0.0


def test_parked_forklift_never_conflicts():
    t = np.arange(0, 4, 1 / 30)
    person = np.c_[np.zeros_like(t), 3.0 - 1.0 * t]  # walks right into a parked forklift
    forklift = np.zeros((len(t), 2))
    out, ev = _simulate(person, forklift)
    assert ev == []
    assert (out["clearance"][:, 0, 0] <= 3.0).any()  # proximity alone would have fired


def test_walking_behind_or_parallel_is_not_a_conflict():
    t = np.arange(0, 6, 1 / 30)
    forklift = np.c_[np.zeros_like(t), -2 + 1.0 * t]
    behind = forklift + [0.0, -2.0]  # follows the forklift at the same speed, 2 m behind its centre
    _, ev = _simulate(behind, forklift)
    assert ev == []
    beside = forklift + [2.5, 0.0]  # walks alongside, 1.9 m from the side
    _, ev = _simulate(beside, forklift)
    assert ev == []


def test_runs():
    assert runs(np.array([0, 1, 1, 0, 1, 0, 0, 1], bool)) == [(1, 2), (4, 4), (7, 7)]
    assert runs(np.zeros(3, bool)) == []


def test_dataset_gt_events_forklifts_parked(dataset):
    """Warehouse_015: both forklifts are parked for all 9000 frames, so §3.5 yields no forklift events."""
    from forksafe.safety import gt_conflict_events

    _, gt = dataset
    ev, st = gt_conflict_events(gt, RULE, ("Forklift",))
    assert st["vehicles"] == 2 and st["vehicle_max_speed"] == 0.0
    assert ev == [] and st["pair_frames_within_d_alert"] > 0
    ev_r, st_r = gt_conflict_events(gt, RULE, ("Transporter",))
    assert st_r["vehicle_max_speed"] > RULE.v_min and len(ev_r) > 0
    for e in ev_r:
        assert e.start <= e.end and e.min_ttc < RULE.ttc_max


def test_rider_is_an_occupant_and_excluded():
    from forksafe.safety import conflict_masks

    t = np.arange(0, 8, 1 / 30)
    forklift = np.c_[np.zeros_like(t), -4 + 1.0 * t]
    rider = forklift + [0.1, 0.2]  # inside the footprint, moving with it
    walker = np.c_[np.zeros_like(t), np.full_like(t, 5.0)]  # stands in its path
    T = len(t)
    out = conflict_masks(
        np.stack([rider, walker], axis=1),
        forklift[:, None, :],
        np.tile([0.6, 1.15], (T, 1, 1)),
        np.zeros((T, 1)),
        RULE,
    )
    assert out["occupant"][:, 0].tolist() == [True, False]
