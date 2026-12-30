#!/usr/bin/env python3
"""Per-class COCO AP from a D-FINE eval dump (runs/<name>/eval/latest.pth) without torch or faster-coco-eval.

The dump is a torch zip whose pickle holds the COCOeval ``eval`` dict (precision[T, R, K, A, M]); only numpy is needed.
Categories are in ascending id order (forksafe DET_CLASSES 0..3). Usage: per_class_from_eval.py <latest.pth> [out.json]
"""

import io
import json
import pickle
import sys
import zipfile

import numpy as np

from forksafe.gt import DET_CLASSES


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        self.__dict__["_state"] = state


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith(("torch", "faster_coco_eval")):
            return _Stub
        return super().find_class(module, name)


def per_class(path):
    z = zipfile.ZipFile(path)
    pk = next(n for n in z.namelist() if n.endswith("data.pkl"))
    ev = _Unpickler(io.BytesIO(z.read(pk))).load()
    p = ev["precision"]  # T x R x K x A x M ; area 0 = all, maxDets index 2 = 100

    def ap(x):
        x = x[x > -1]
        return float(x.mean()) if x.size else float("nan")

    out = {}
    for k, name in enumerate(DET_CLASSES[: p.shape[2]]):
        out[name] = {"AP": ap(p[:, :, k, 0, 2]), "AP50": ap(p[0, :, k, 0, 2]), "AP75": ap(p[5, :, k, 0, 2])}
    out["mean"] = {m: float(np.mean([out[c][m] for c in DET_CLASSES[: p.shape[2]]])) for m in ("AP", "AP50", "AP75")}
    return out


if __name__ == "__main__":
    res = per_class(sys.argv[1])
    for c, v in res.items():
        print(f"{c:12s} AP {v['AP']:.3f} AP50 {v['AP50']:.3f} AP75 {v['AP75']:.3f}")
    if len(sys.argv) > 2:
        json.dump(res, open(sys.argv[2], "w"), indent=2)
