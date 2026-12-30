import json

import numpy as np

from forksafe.dataprep import build_coco
from forksafe.gt import _iter_frames, build_gt_cache, load_gt


def _write_gt(path, one_line_per_frame=True):
    frames = {}
    for f in range(3):
        frames[str(f)] = [
            {
                "object type": "Person",
                "object id": 5,
                "3d location": [1.0 + f, 2.0, 0.9],
                "3d bounding box scale": [0.6, 0.4, 1.8],
                "3d bounding box rotation": [0, 0, 0.1],
                "2d bounding box visible": {"Camera": [10, 20, 60, 220], "Camera_01": [0, 0, 3, 5]},
            },
            {
                "object type": "Forklift",
                "object id": 9,
                "3d location": [4.0, -1.0, 1.07],
                "3d bounding box scale": [1.2, 2.3, 2.15],
                "3d bounding box rotation": [0, 0, -1.0],
                "2d bounding box visible": {"Camera_01": [100, 100, 400, 500]},
            },
        ]
    if one_line_per_frame:
        body = ",\n".join(f'"{k}": {json.dumps(v)}' for k, v in frames.items())
        path.write_text("{\n" + body + "\n}")
    else:
        path.write_text(json.dumps(frames, indent=1))


def test_streaming_and_fallback_parsers_agree(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    _write_gt(a, True)
    _write_gt(b, False)
    assert list(_iter_frames(a)) == list(_iter_frames(b))


def test_cache_roundtrip(tmp_path):
    js = tmp_path / "ground_truth.json"
    _write_gt(js)
    gt = load_gt(js, tmp_path / "gt.npz", ["Camera", "Camera_01"])
    assert gt.num_frames == 3 and len(gt.oid) == 6 and len(gt.box_obj) == 9
    assert gt.cameras == ["Camera", "Camera_01"]
    r = gt.rows(1)
    np.testing.assert_allclose(gt.loc[r][0], [2.0, 2.0, 0.9])
    b = gt.camera_boxes("Camera_01", (0, 2))
    assert len(b["frame"]) == 4 and set(b["oid"]) == {5, 9}
    ids, cls, xy = gt.tracks([0])
    assert ids.tolist() == [5] and xy.shape == (3, 1, 2)
    # rebuild is skipped when the cache matches the source size
    mtime = (tmp_path / "gt.npz").stat().st_mtime_ns
    build_gt_cache  # noqa: B018 - referenced for API presence
    load_gt(js, tmp_path / "gt.npz")
    assert (tmp_path / "gt.npz").stat().st_mtime_ns == mtime


def test_build_coco_marks_tiny_boxes_ignored(tmp_path):
    js = tmp_path / "ground_truth.json"
    _write_gt(js)
    gt = load_gt(js, tmp_path / "gt.npz", ["Camera", "Camera_01"])
    coco = build_coco(gt, (0, 3), 2, ["Camera", "Camera_01"])
    assert [im["frame"] for im in coco["images"]] == [0, 2, 0, 2]
    tiny = [a for a in coco["annotations"] if a["bbox"][2] < 4]
    assert tiny and all(a["iscrowd"] == 1 for a in tiny)
    fork = [a for a in coco["annotations"] if a["category_id"] == 1]
    assert len(fork) == 2 and fork[0]["bbox"] == [100.0, 100.0, 300.0, 400.0] and fork[0]["iscrowd"] == 0
