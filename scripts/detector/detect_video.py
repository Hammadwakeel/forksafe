#!/usr/bin/env python3
"""Run a fine-tuned D-FINE TensorRT engine over camera videos (every ``--step``-th frame of a range) and save
the detections for the PC-side BEV pipeline (inside the Jetson container).

Decoding: OpenCV, sequential grab/retrieve from frame 0 (CPU), as in dataprep.extract_frames.
Preprocessing as in eval_trt.py. Detections with score >=
``--min-score`` are kept (top 300 per image from the NMS-free head). Output (.npz): camera, frame, label, score,
xyxy (original pixels), plus the run settings.
Usage: detect_video.py --engine E --size 640 --videos DIR --frames 4500 5400 --step 3 --out dets.npz
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_trt import Engine  # noqa: E402


def flush(eng, buf: list, meta: list, ci: int, min_score: float, rows: dict) -> float:
    """Run one batch, append its detections to ``rows``, clear the batch. Returns engine seconds."""
    if not buf:
        return 0.0
    x = torch.from_numpy(np.stack(buf)).cuda().float().div_(255.0)
    sz = torch.tensor([m[1] for m in meta], dtype=torch.int64).cuda()
    te = time.time()
    o = eng(x, sz)
    dt = time.time() - te
    lab, box, sc = (o["labels"].cpu().numpy(), o["boxes"].float().cpu().numpy(), o["scores"].float().cpu().numpy())
    for i, (f, _) in enumerate(meta):
        k = sc[i] >= min_score
        rows["camera"].append(np.full(k.sum(), ci, np.int16))
        rows["frame"].append(np.full(k.sum(), f, np.int32))
        rows["label"].append(lab[i][k].astype(np.int16))
        rows["score"].append(sc[i][k].astype(np.float32))
        rows["xyxy"].append(box[i][k].astype(np.float32))
    buf.clear()
    meta.clear()
    return dt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--cameras", nargs="*", default=None, help="default: every *.mp4 in --videos")
    ap.add_argument("--frames", type=int, nargs=2, required=True)
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--min-score", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    eng = Engine(args.engine)
    vids = sorted(Path(args.videos).glob("*.mp4"))
    if args.cameras:
        vids = [v for v in vids if v.stem in set(args.cameras)]
    lo, hi = args.frames
    rows = {k: [] for k in ("camera", "frame", "label", "score", "xyxy")}
    t0 = time.time()
    n_img = 0
    t_eng = 0.0
    for ci, v in enumerate(vids):
        cap = cv2.VideoCapture(str(v))
        buf, meta = [], []
        f = 0  # decode sequentially from frame 0: container seeking is not frame-exact for every file
        while f < hi:
            if not cap.grab():
                break
            if f >= lo and (f - lo) % args.step == 0:
                ok, img = cap.retrieve()
                if not ok:
                    break
                h, w = img.shape[:2]
                x = cv2.resize(img, (args.size, args.size), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
                buf.append(np.ascontiguousarray(x.transpose(2, 0, 1)))
                meta.append((f, (w, h)))
                n_img += 1
                if len(buf) == args.batch:
                    t_eng += flush(eng, buf, meta, ci, args.min_score, rows)
            f += 1
        t_eng += flush(eng, buf, meta, ci, args.min_score, rows)
        cap.release()
        print(f"{v.stem}: frames {lo}-{f}, total images {n_img}, {time.time() - t0:.0f} s", flush=True)
    out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in rows.items()}
    np.savez_compressed(
        args.out,
        cameras=np.array([v.stem for v in vids]),
        engine=args.engine,
        size=args.size,
        step=args.step,
        frames=np.array([lo, hi]),
        min_score=args.min_score,
        **out,
    )
    print(f"{n_img} images, {len(out['score'])} detections, wall {time.time() - t0:.0f} s, engine {t_eng:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
