"""Detector training data from the GT 2D boxes (design §2 splits).

Stage 1 (``build_coco_sets``, needs only the GT): COCO-format JSONs per split and camera group.
Stage 2 (``extract_frames``, needs the videos): JPEG frames referenced by those JSONs.

Images live in ``<out>/images/<camera>/<frame:05d>.jpg``; one image is shared by every JSON that uses it.
Category ids are 0..3 in ``gt.DET_CLASSES`` order (Person, Forklift, Transporter, NovaCarter).
Boxes smaller than ``min_h`` x ``min_w`` px are kept with ``iscrowd = 1``: DETR-style loaders drop them from
training and pycocotools treats them as ignore regions (neither TP nor FN, detections on them not FP).
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from .gt import DET_CLASSES, GroundTruth
from .splits import HOLDOUT_CAMERAS, SPLITS, TRAIN_CAMERAS


def image_name(camera: str, frame: int) -> str:
    return f"{camera}/{frame:05d}.jpg"


def build_coco(
    gt: GroundTruth,
    frames: Tuple[int, int],
    step: int,
    cameras: Sequence[str],
    width: int = 1920,
    height: int = 1080,
    min_h: float = 10.0,
    min_w: float = 4.0,
) -> dict:
    images: List[dict] = []
    anns: List[dict] = []
    frame_ids = list(range(frames[0], frames[1], step))
    for camera in cameras:
        b = gt.camera_boxes(camera, frames)
        keep = (b["frame"] - frames[0]) % step == 0
        fr, cls, oid, xyxy = b["frame"][keep], b["cls"][keep], b["oid"][keep], b["xyxy"][keep]
        xyxy = np.clip(xyxy, 0, [width, height, width, height])
        order = np.argsort(fr, kind="stable")
        fr, cls, oid, xyxy = fr[order], cls[order], oid[order], xyxy[order]
        starts = np.searchsorted(fr, frame_ids)
        ends = np.searchsorted(fr, frame_ids, side="right")
        for f, s, e in zip(frame_ids, starts, ends):
            img_id = len(images)
            images.append(
                {
                    "id": img_id,
                    "file_name": image_name(camera, f),
                    "width": width,
                    "height": height,
                    "camera": camera,
                    "frame": f,
                }
            )
            for k in range(s, e):
                x1, y1, x2, y2 = (float(v) for v in xyxy[k])
                w, h = x2 - x1, y2 - y1
                if w <= 0 or h <= 0 or int(cls[k]) >= len(DET_CLASSES):
                    continue
                anns.append(
                    {
                        "id": len(anns),
                        "image_id": img_id,
                        "category_id": int(cls[k]),
                        "bbox": [x1, y1, w, h],
                        "area": w * h,
                        "iscrowd": int(h < min_h or w < min_w),
                        "track_id": int(oid[k]),
                    }
                )
    return {
        "info": {
            "description": "ForkSafe detector data from NVIDIA PhysicalAI-SmartSpaces Warehouse_015 GT boxes",
            "licence": "CC BY 4.0 (NVIDIA PhysicalAI-SmartSpaces)",
            "frames": list(frames),
            "step": step,
        },
        "images": images,
        "annotations": anns,
        "categories": [{"id": i, "name": c} for i, c in enumerate(DET_CLASSES)],
    }


def build_coco_sets(
    gt: GroundTruth,
    out_dir: Path,
    steps: Mapping[str, int],
    min_h: float = 10.0,
    min_w: float = 4.0,
) -> Dict[str, dict]:
    """Writes train.json (training cameras), val/test.json (training cameras), val/test_holdout.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = {
        "train": ("train", TRAIN_CAMERAS),
        "val": ("val", TRAIN_CAMERAS),
        "val_holdout": ("val", HOLDOUT_CAMERAS),
        "test": ("test", TRAIN_CAMERAS),
        "test_holdout": ("test", HOLDOUT_CAMERAS),
    }
    summary: Dict[str, dict] = {}
    for name, (split, cams) in groups.items():
        coco = build_coco(gt, SPLITS[split], steps[split], cams, min_h=min_h, min_w=min_w)
        with open(out_dir / f"{name}.json", "w", encoding="utf-8") as f:
            json.dump(coco, f)
        per_cls = {c: 0 for c in DET_CLASSES}
        ign = 0
        for a in coco["annotations"]:
            if a["iscrowd"]:
                ign += 1
            else:
                per_cls[DET_CLASSES[a["category_id"]]] += 1
        summary[name] = {
            "split": split,
            "frames": list(SPLITS[split]),
            "step": steps[split],
            "cameras": list(cams),
            "images": len(coco["images"]),
            "boxes": per_cls,
            "ignored_small_boxes": ign,
        }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def frames_needed(json_paths: Iterable[Path]) -> Dict[str, List[int]]:
    need: Dict[str, set] = {}
    for p in json_paths:
        with open(p, encoding="utf-8") as f:
            for im in json.load(f)["images"]:
                need.setdefault(im["camera"], set()).add(int(im["frame"]))
    return {c: sorted(v) for c, v in need.items()}


def _extract_one(args: Tuple[str, str, List[int], str, int]) -> Tuple[str, int, int]:
    import cv2

    video, camera, frames, out_dir, quality = args
    out = Path(out_dir) / camera
    out.mkdir(parents=True, exist_ok=True)
    todo = [f for f in frames if not (out / f"{f:05d}.jpg").exists()]
    if not todo:
        return camera, 0, len(frames)
    want = set(todo)
    last = max(todo)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    i, written = 0, 0
    while i <= last:
        ok = cap.grab()
        if not ok:
            raise RuntimeError(f"{video}: stream ended at frame {i}, needed up to {last}")
        if i in want:
            ok, img = cap.retrieve()
            if not ok:
                raise RuntimeError(f"{video}: decode failed at frame {i}")
            tmp = out / f"{i:05d}.tmp.jpg"
            cv2.imwrite(str(tmp), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
            tmp.replace(out / f"{i:05d}.jpg")
            written += 1
        i += 1
    cap.release()
    return camera, written, len(frames)


def extract_frames(
    videos: Mapping[str, Path], need: Mapping[str, List[int]], out_dir: Path, quality: int = 95, workers: int = 2
) -> List[Tuple[str, int, int]]:
    """Sequentially decode each video (exact frame indices; no seeking) and write the needed frames."""
    jobs = [(str(videos[c]), c, fr, str(out_dir), quality) for c, fr in need.items()]
    if workers <= 1:
        return [_extract_one(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_extract_one, jobs))
