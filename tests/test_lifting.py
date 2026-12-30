import numpy as np

from forksafe.gt import box_corners
from forksafe.lifting import ClassPrior, fuse_views, lift_boxes
from forksafe.splits import VAL
from tests.conftest import look_at_camera


def _render_box(cam, center_xy, scale, yaw):
    loc = np.array([center_xy[0], center_xy[1], scale[2] / 2])
    C = box_corners(loc, np.asarray(scale), np.array([yaw]))[0]
    uv, _ = cam.project(C)
    return np.array([uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()])


def test_vanishing_point_axis_makes_thin_upright_object_exact():
    cam = look_at_camera([0, -12, 7], [0, 5, 0])
    box = _render_box(cam, (4.0, 3.0), (0.01, 0.01, 1.8), 0.0)  # off-centre: its image is slanted
    xy, cov = lift_boxes(cam, box[None], np.array([0]), method="homography", use_vp=True)
    np.testing.assert_allclose(xy[0], [4.0, 3.0], atol=0.006)  # box bottom = near edge (0.005 m)
    assert np.all(np.linalg.eigvalsh(cov[0]) > 0)
    xy0, _ = lift_boxes(cam, box[None], np.array([0]), method="homography")  # classic bottom-centre
    assert np.linalg.norm(xy0[0] - [4.0, 3.0]) > 10 * np.linalg.norm(xy[0] - [4.0, 3.0])


def test_height_prior_beats_homography_for_vehicle():
    rng = np.random.default_rng(1)
    pri = {1: ClassPrior(height=2.15, radius=0.8, use_top=True)}
    errs = {"homography": [], "height_prior": []}
    for k in range(40):
        cam = look_at_camera([rng.uniform(-8, 8), -12, rng.uniform(4, 9)], [0, 5, 0], cid=f"c{k}")
        xy0 = (rng.uniform(-4, 4), rng.uniform(0, 10))
        box = _render_box(cam, xy0, (1.2, 2.3, 2.15), rng.uniform(-np.pi, np.pi))
        for m in errs:
            xy, _ = lift_boxes(cam, box[None], np.array([1]), method=m, priors=pri)
            errs[m].append(np.linalg.norm(xy[0] - xy0))
    assert np.median(errs["height_prior"]) < 0.5 * np.median(errs["homography"])
    assert np.median(errs["height_prior"]) < 0.35


def test_fuse_views_intersects_rays_and_rejects_outlier():
    truth = np.array([2.0, 3.0])
    # two orthogonal elongated uncertainties: x well known from view 0, y from view 1
    cov = np.array([[[0.01, 0], [0, 4.0]], [[4.0, 0], [0, 0.01]]])
    xy = np.array([[2.0, 4.5], [0.5, 3.0]])
    x, P = fuse_views(xy, cov, model_sigma=0.0)
    np.testing.assert_allclose(x, truth, atol=0.05)
    assert np.trace(P) < 0.05
    # an occluded-feet outlier among consistent views barely moves the robust estimate
    xy3 = np.array([[2.0, 3.0], [2.05, 2.98], [1.97, 3.02], [5.0, 7.0]])
    cov3 = np.repeat((0.05**2 * np.eye(2))[None], 4, axis=0)
    xr, _ = fuse_views(xy3, cov3, model_sigma=0.0, huber_k=1.0)
    xm = xy3.mean(axis=0)
    assert np.linalg.norm(xr - truth) < 0.25 * np.linalg.norm(xm - truth)


def test_dataset_lifting_errors_val(dataset):
    """Lift the GT 2D boxes of the validation segment and compare with the GT 3D centres (metres)."""
    from forksafe import eval_geometry as eg
    from forksafe.lifting import DEFAULT_PRIORS

    cams, gt = dataset
    pri = eg.fit_priors_on_train(cams, gt, (0, 4500), 30, DEFAULT_PRIORS)
    hom = eg.lifting_errors(eg.lift_all(cams, gt, VAL, 30, "homography", pri))
    lifted = eg.lift_all(cams, gt, VAL, 30, "height_prior", pri)
    hp = eg.lifting_errors(lifted)
    assert hom["Person"]["bottom_visible"]["p50"] < 0.25
    assert hp["Forklift"]["all"]["p50"] < 0.6 * hom["Forklift"]["all"]["p50"]
    mv = eg.multiview_errors(gt, lifted)
    assert mv["Person"]["fused"]["p50"] < 0.10
    assert mv["Person"]["fused"]["p90"] < mv["Person"]["naive_average"]["p90"]
    assert mv["Forklift"]["fused"]["p50"] < 0.25
