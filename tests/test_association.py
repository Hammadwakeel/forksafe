import numpy as np

from forksafe.association import AssocParams, Detections, associate_frame, foot_height_ratio, lift_frame
from forksafe.lifting import ClassPrior
from tests.conftest import look_at_camera

PRIORS = {c: ClassPrior(height=1.8, radius=0.0, use_top=False) for c in range(6)}


def person_box(cam, xy, h=1.8, half_w=0.25):
    """Image box of an upright person: foot/head points on the vertical axis, width from a lateral offset."""
    foot, _ = cam.project(np.array([[xy[0], xy[1], 0.0]]))
    head, _ = cam.project(np.array([[xy[0], xy[1], h]]))
    side, _ = cam.project(np.array([[xy[0] + half_w, xy[1], 0.5 * h], [xy[0], xy[1] + half_w, 0.5 * h]]))
    mid, _ = cam.project(np.array([[xy[0], xy[1], 0.5 * h]]))
    w = np.max(np.abs(side[:, 0] - mid[0, 0]))
    u = 0.5 * (foot[0, 0] + head[0, 0])
    return np.array([u - w, head[0, 1], u + w, foot[0, 1]])


def cameras():
    return [
        look_at_camera([-8, -8, 6], [0, 0, 0], cid="a"),
        look_at_camera([8, -8, 6], [0, 0, 0], cid="b"),
        look_at_camera([0, 10, 6], [0, 0, 0], cid="c"),
    ]


def frame_dets(cams, people, bottom_cut=None):
    out = []
    for ci, cam in enumerate(cams):
        boxes = np.array([person_box(cam, p) for p in people])
        if bottom_cut is not None and bottom_cut[0] == ci:
            b = boxes[bottom_cut[1]]
            b[3] -= 0.4 * (b[3] - b[1])  # occluder hides the lower 40 %
        out.append(Detections(boxes, np.zeros(len(people), int), np.ones(len(people))))
    return out


def test_three_people_three_cameras():
    cams = cameras()
    people = np.array([[0.0, 0.0], [3.0, 1.0], [-2.0, 2.5]])
    fr = lift_frame(cams, frame_dets(cams, people), PRIORS)
    assert fr.reliable.all()
    clusters = associate_frame(fr)
    assert len(clusters) == 3
    for c in clusters:
        assert len(c.members) == 3 and len(c.cams) == 3
        assert np.min(np.linalg.norm(people - c.xy, axis=1)) < 0.1
        assert c.score == 1.0 and c.reliable


def test_one_detection_per_camera_per_cluster():
    cams = cameras()
    people = np.array([[0.0, 0.0], [0.45, 0.0]])  # closer than the association gate
    clusters = associate_frame(lift_frame(cams, frame_dets(cams, people), PRIORS))
    for c in clusters:
        cam_ids = [m[0] for m in c.members]
        assert len(cam_ids) == len(set(cam_ids))
    assert sum(len(c.members) for c in clusters) == 6


def test_occluded_foot_is_unreliable_but_still_joins():
    cams = cameras()
    people = np.array([[0.0, 0.0], [4.0, -1.0]])
    fr = lift_frame(cams, frame_dets(cams, people, bottom_cut=(0, 1)), PRIORS)
    bad = (fr.cam == 0) & (fr.det == 1)
    assert not fr.reliable[bad].any() and fr.reliable[~bad].all()
    assert np.linalg.norm(fr.xy[bad][0] - people[1]) > 1.0  # the raw lift is far off along the ray
    clusters = associate_frame(fr)
    assert len(clusters) == 2
    c1 = min(clusters, key=lambda c: np.linalg.norm(c.xy - people[1]))
    assert len(c1.members) == 3  # joined through its inflated along-ray covariance
    assert np.linalg.norm(c1.xy - people[1]) < 0.15  # ... with little weight


def test_unreliable_only_cluster_gets_low_score():
    cams = cameras()[:1]
    fr = lift_frame(cams, frame_dets(cams, np.array([[1.0, 1.0]]), bottom_cut=(0, 0)), PRIORS)
    (c,) = associate_frame(fr, AssocParams(unreliable_score=0.3))
    assert not c.reliable and abs(c.score - 0.3) < 1e-9


def test_height_ratio_is_one_for_a_full_person():
    cam = cameras()[0]
    box = person_box(cam, (1.0, 2.0))[None]
    r = foot_height_ratio(cam, box, np.array([[1.0, 2.0]]), np.array([1.8]))
    assert abs(r[0] - 1.0) < 0.02


def test_classes_never_mix():
    cams = cameras()
    people = np.array([[0.0, 0.0]])
    dets = frame_dets(cams, people)
    dets[1].cls[:] = 1  # same place, other class in camera b
    clusters = associate_frame(lift_frame(cams, dets, PRIORS))
    assert sorted(len(c.members) for c in clusters) == [1, 2]
    assert {c.cls for c in clusters} == {0, 1}


def test_far_views_count_as_localised_only_when_rays_cross():
    cams = cameras()[:2]  # rays to the origin cross at 90 deg
    p = AssocParams(reliable_range={0: 1.0}, triangulation_min_angle=40.0)  # every view "far"
    fr = lift_frame(cams, frame_dets(cams, np.array([[0.5, 0.5]])), PRIORS, params=p)
    assert not fr.reliable.any()
    (c,) = associate_frame(fr, p)
    assert c.reliable and c.score == 1.0
    (c1,) = associate_frame(lift_frame(cams[:1], frame_dets(cams[:1], np.array([[0.5, 0.5]])), PRIORS, params=p), p)
    assert not c1.reliable
