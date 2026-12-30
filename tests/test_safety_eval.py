import numpy as np

from forksafe.gt import GroundTruth
from forksafe.mtmc import TrackingOutput
from forksafe.safety import ConflictEvent, SafetyRule
from forksafe.safety_eval import (
    assign_tracks,
    heading_from_velocity,
    hysteresis,
    match_events,
    system_alerts,
)

RULE10 = SafetyRule(fps=10.0)
FOOT = {1: (2.0, 1.0)}


def scenario(forklift_speed=1.0, steps=80):
    """Forklift drives +x along y=0; a person at x=5 walks from y=2.5 towards its lane at 0.6 m/s."""
    frames = np.arange(steps) * 3
    t = np.arange(steps) * 0.1
    f_xy = np.c_[forklift_speed * t, np.zeros(steps)]
    p_xy = np.tile([5.0, 2.5], (steps, 1)) + np.c_[np.zeros(steps), -0.6 * t]
    out = TrackingOutput(frames, [], [], [])
    for k in range(steps):
        out.ids.append(np.array([7, 9]))
        out.cls.append(np.array([0, 1]))
        out.xy.append(np.array([p_xy[k], f_xy[k]]))
    return out, p_xy, f_xy


def test_hysteresis_k_of_n():
    c = np.array([0, 1, 0, 1, 1, 0, 0, 0, 0], bool)
    assert hysteresis(c, 2, 3).tolist() == [False, False, False, True, True, True, False, False, False]
    assert hysteresis(c, 1, 1).tolist() == c.tolist()


def test_heading_holds_when_slow():
    v = np.array([[[1.0, 0.0]], [[0.0, 1.0]], [[0.01, 0.0]], [[np.nan, np.nan]]])
    yaw = heading_from_velocity(v, 0.3)[:, 0]
    assert np.allclose(yaw, [0.0, np.pi / 2, np.pi / 2, np.pi / 2])


def test_alert_for_approaching_forklift_only_when_it_moves():
    out, _, _ = scenario(1.0)
    alerts, st = system_alerts(out, RULE10, FOOT, k=2, n=3)
    assert len(alerts) == 1 and alerts[0].person_tid == 7 and alerts[0].vehicle_tid == 9
    out0, _, _ = scenario(0.0)
    alerts0, _ = system_alerts(out0, RULE10, FOOT, k=2, n=3)
    assert alerts0 == []


def _gt_from(p_xy, f_xy, frames):
    T = len(frames)
    frame = np.repeat(frames, 2)
    oid = np.tile([100, 200], T)
    cls = np.tile([0, 1], T).astype(np.int8)
    loc = np.zeros((2 * T, 3))
    loc[0::2, :2] = p_xy + 0.2  # GT 0.28 m from the tracks
    loc[1::2, :2] = f_xy
    z = np.zeros(0, int)
    return GroundTruth(
        frame=frame,
        oid=oid,
        cls=cls,
        loc=loc,
        scale=np.ones((2 * T, 3)),
        rot=np.zeros((2 * T, 3)),
        box_obj=z,
        box_cam=z,
        box_xyxy=np.zeros((0, 4)),
        cameras=["c"],
    )


def test_assignment_and_event_matching():
    out, p_xy, f_xy = scenario(1.0)
    alerts, _ = system_alerts(out, RULE10, FOOT, k=2, n=3)
    # dense GT at 30 FPS is not needed: rows only at the evaluated frames
    gt = _gt_from(p_xy, f_xy, out.frames)
    assign = assign_tracks(gt, out, [0, 1])
    assert assign[10] == {7: 100, 9: 200}
    a = alerts[0]
    ev = ConflictEvent(100, 200, "Forklift", a.start + 9, a.end, a.end + 15, 0.5, 0.8)
    res = match_events(alerts, [ev], assign, out.frames)
    assert res["recall"] == 1.0 and res["precision"] == 1.0
    assert abs(res["lead_s_median"] - (ev.closest_frame - a.start) / 30) < 1e-9
    # an event of another pair is missed and the alert becomes a false alarm
    other = ConflictEvent(101, 200, "Forklift", a.start, a.end, a.end, 0.5, 0.8)
    res2 = match_events(alerts, [other], assign, out.frames, n_cameras=2)
    assert res2["recall"] == 0.0 and res2["precision"] == 0.0 and res2["false_alarms"] == 1
    hours = (out.frames[-1] - out.frames[0] + 3) / 30 / 3600
    assert abs(res2["false_alarms_per_camera_hour"] - 1 / (2 * hours)) < 1e-6


def test_alert_outside_window_does_not_match():
    out, p_xy, f_xy = scenario(1.0)
    alerts, _ = system_alerts(out, RULE10, FOOT, k=2, n=3)
    gt = _gt_from(p_xy, f_xy, out.frames)
    assign = assign_tracks(gt, out, [0, 1])
    a = alerts[0]
    late = a.end + 31 + 60  # event starts > 2 s after the alert ended
    ev = ConflictEvent(100, 200, "Forklift", late, late + 10, late + 10, 0.5, 0.8)
    assert match_events(alerts, [ev], assign, out.frames)["recall"] == 0.0
