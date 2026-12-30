import numpy as np

from forksafe.gt import box_corners
from forksafe.splits import VAL
from tests.conftest import look_at_camera


def test_synthetic_roundtrip_floor_and_plane():
    cam = look_at_camera([0, -10, 6], [0, 5, 0])
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(-5, 5, 50), rng.uniform(0, 10, 50)]
    for z in (0.0, 1.7):
        uv, depth = cam.project(np.c_[pts, np.full(50, z)])
        assert (depth > 0).all()
        back = cam.image_to_plane(uv, z)
        np.testing.assert_allclose(back, pts, atol=1e-9)
    # homography == P restricted to the floor
    uv0, _ = cam.project(np.c_[pts, np.zeros(50)])
    X = np.c_[pts, np.ones(50)] @ cam.H.T
    np.testing.assert_allclose(X[:, :2] / X[:, 2:], uv0, atol=1e-9)


def test_rays_pass_through_points():
    cam = look_at_camera([3, -8, 5], [0, 4, 0])
    p = np.array([[1.0, 2.0, 0.5]])
    uv, _ = cam.project(p)
    o, d = cam.rays(uv)
    s = np.dot(p[0] - o, d[0])
    np.testing.assert_allclose(o + s * d[0], p[0], atol=1e-9)


def test_jacobian_matches_finite_difference():
    cam = look_at_camera([0, -10, 6], [0, 5, 0])
    uv = np.array([[900.0, 700.0], [1500.0, 600.0]])
    J = cam.plane_jacobian(uv, 0.0, eps=1e-3)
    e = 1e-2
    num = np.stack(
        [
            (cam.image_to_plane(uv + [e, 0]) - cam.image_to_plane(uv - [e, 0])) / (2 * e),
            (cam.image_to_plane(uv + [0, e]) - cam.image_to_plane(uv - [0, e])) / (2 * e),
        ],
        axis=-1,
    )
    np.testing.assert_allclose(J, num, rtol=1e-4)


def test_dataset_calibration_consistent(dataset):
    cams, _ = dataset
    assert len(cams) == 13
    for cam in cams.values():
        assert cam.center[2] > 1.5  # all cameras are mounted above the floor (lowest is at 2.0 m)
        np.testing.assert_allclose(cam.H, cam.P[:, [0, 1, 3]])


def test_gt_3d_projects_onto_gt_2d_boxes(dataset):
    """Project GT 3D boxes into every camera; the projected top edge and floor point match the 2D boxes."""
    cams, gt = dataset
    from forksafe.eval_geometry import projection_errors

    pe = projection_errors(cams, gt, VAL, step=30)
    person = pe["Person"]
    assert person["iou"]["n"] > 5000
    assert person["top_px"]["p50"] < 6.0  # head top
    assert person["foot_u_px"]["p50"] < 8.0  # GT centre on the floor vs box bottom-centre
    assert person["foot_v_px"]["p50"] < 8.0
    for name in ("Forklift", "Transporter"):
        assert pe[name]["iou"]["p50"] > 0.7  # rigid boxes: the projected 3D box is tight


def test_box_corners_shape_and_extent():
    c = box_corners(np.array([1.0, 2.0, 0.5]), np.array([2.0, 1.0, 1.0]), np.array([np.pi / 2]))
    assert c.shape == (1, 8, 3)
    np.testing.assert_allclose(c[0, :, 0].max() - c[0, :, 0].min(), 1.0, atol=1e-9)  # rotated 90 deg
    np.testing.assert_allclose(c[0, :, 2].min(), 0.0, atol=1e-9)
