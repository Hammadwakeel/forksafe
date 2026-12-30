#!/usr/bin/env python3
"""Run a D-FINE TensorRT engine over a COCO-format split and report COCO AP per class (pycocotools).

Preprocessing matches D-FINE eval: plain resize to S x S (no letterbox), RGB, [0, 1], no normalisation.
``--label-map coco-person`` evaluates a COCO-pretrained model zero-shot on Person only (COCO class 0 ->
category 0); ``--label-map identity`` is for models fine-tuned on the 4 ForkSafe classes.
Writes <out>.json with metrics and <out>_dets.json with all detections (top-300 per image, no threshold).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

TRT_TO_TORCH = {
    getattr(trt, name): dt
    for name, dt in [
        ("float32", torch.float32),
        ("float16", torch.float16),
        ("int32", torch.int32),
        ("int64", torch.int64),  # TensorRT >= 9 only
        ("bool", torch.bool),
    ]
    if hasattr(trt, name)
}


class Engine:
    def __init__(self, path: str) -> None:
        logger = trt.Logger(trt.Logger.WARNING)
        with open(path, "rb") as f, trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.stream = torch.cuda.Stream()

    def __call__(self, images: torch.Tensor, sizes: torch.Tensor) -> dict:
        n = images.shape[0]
        feeds = {"images": images.contiguous(), "orig_target_sizes": sizes.contiguous()}
        outs = {}
        for name in self.names:
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                t = feeds[name].to(TRT_TO_TORCH[self.engine.get_tensor_dtype(name)])
                feeds[name] = t
                self.ctx.set_input_shape(name, tuple(t.shape))
                self.ctx.set_tensor_address(name, t.data_ptr())
        for name in self.names:
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                shape = tuple(self.ctx.get_tensor_shape(name))
                shape = (n,) + shape[1:] if shape[0] == -1 else shape
                t = torch.empty(shape, dtype=TRT_TO_TORCH[self.engine.get_tensor_dtype(name)], device="cuda")
                outs[name] = t
                self.ctx.set_tensor_address(name, t.data_ptr())
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return outs


def load(path: Path, size: int) -> tuple:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape[:2]
    x = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
    return np.ascontiguousarray(x.transpose(2, 0, 1)), (w, h)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--label-map", choices=["coco-person", "identity"], default="identity")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gt = COCO(args.ann)
    img_ids = sorted(gt.getImgIds())
    infos = gt.loadImgs(img_ids)
    eng = Engine(args.engine)
    dets = []
    t_inf = 0.0
    t0 = time.time()
    root = Path(args.images)
    with ThreadPoolExecutor(6) as pool:
        batches = [infos[i : i + args.batch] for i in range(0, len(infos), args.batch)]
        futs = [pool.map(lambda im: load(root / im["file_name"], args.size), b) for b in batches[:2]]
        for bi, b in enumerate(batches):
            loaded = list(futs[bi])
            if bi + 2 < len(batches):
                futs.append(pool.map(lambda im: load(root / im["file_name"], args.size), batches[bi + 2]))
            x = torch.from_numpy(np.stack([a for a, _ in loaded])).cuda().float().div_(255.0)
            sz = torch.tensor([s for _, s in loaded], dtype=torch.int64, device="cuda")
            ts = time.time()
            out = eng(x, sz)
            t_inf += time.time() - ts
            labels = out["labels"].cpu().numpy()
            boxes = out["boxes"].float().cpu().numpy()
            scores = out["scores"].float().cpu().numpy()
            for k, im in enumerate(b):
                lab, box, sc = labels[k], boxes[k], scores[k]
                if args.label_map == "coco-person":
                    keep = lab == 0
                    lab = np.zeros(keep.sum(), dtype=np.int64)
                    box, sc = box[keep], sc[keep]
                for c, bb, s in zip(lab, box, sc):
                    x1, y1, x2, y2 = (float(v) for v in bb)
                    dets.append(
                        {
                            "image_id": im["id"],
                            "category_id": int(c),
                            "bbox": [x1, y1, x2 - x1, y2 - y1],
                            "score": float(s),
                        }
                    )
    wall = time.time() - t0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out + "_dets.json", "w") as f:
        json.dump(dets, f)
    cats = [0] if args.label_map == "coco-person" else sorted(gt.getCatIds())
    res = {
        "engine": args.engine,
        "ann": args.ann,
        "size": args.size,
        "images": len(infos),
        "label_map": args.label_map,
        "wall_s": wall,
        "engine_s": t_inf,
        "per_class": {},
    }
    dt = gt.loadRes(dets) if dets else None
    names = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]
    for c in cats + ["all"]:
        if dt is None:
            break
        ev = COCOeval(gt, dt, "bbox")
        ev.params.catIds = cats if c == "all" else [c]
        with contextlib.redirect_stdout(io.StringIO()):
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        key = "all" if c == "all" else gt.loadCats([c])[0]["name"]
        res["per_class"][key] = {n: float(v) for n, v in zip(names, ev.stats)}
        res["per_class"][key]["num_gt"] = len(gt.getAnnIds(imgIds=img_ids, catIds=ev.params.catIds, iscrowd=False))
    with open(args.out + ".json", "w") as f:
        json.dump(res, f, indent=2)
    for k, v in res["per_class"].items():
        print(f"{k:12s} AP {v['AP']:.4f} AP50 {v['AP50']:.4f} AP75 {v['AP75']:.4f} APs {v['APs']:.4f} n={v['num_gt']}")
    print(f"images {len(infos)} wall {wall:.1f}s engine {t_inf:.1f}s")


if __name__ == "__main__":
    main()
