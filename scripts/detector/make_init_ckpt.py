#!/usr/bin/env python3
"""COCO-pretrained D-FINE -> 4-class initial checkpoint for fine-tuning (inside the container).

D-FINE's tuning loader drops class-specific tensors whose shapes differ (80 COCO classes vs 4), which would
re-initialise the Person classifier from scratch. Here every class-shaped tensor (score heads: 80 rows,
denoising class embedding: 81 rows = 80 + padding) is rebuilt with 4 (+1) rows:
  row 0 (Person) <- COCO row 0 (person); rows 1-3 (Forklift, Transporter, NovaCarter) <- D-FINE's own fresh
  initialisation of a 4-class model (COCO has no forklift/robot class); padding row <- COCO padding row.
All other tensors are copied unchanged. Output: {"model": state_dict} for ``train.py -t``.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.environ.get("DFINE_ROOT", "/opt/D-FINE"))
from src.core import YAMLConfig  # noqa: E402

COCO_PERSON = 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True, help="the generated 4-class fine-tuning config")
    ap.add_argument("-r", "--weights", required=True)
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()
    cfg = YAMLConfig(args.config)
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    fresh = cfg.model.state_dict()
    ck = torch.load(args.weights, map_location="cpu")
    coco = ck["ema"]["module"] if "ema" in ck else ck["model"]
    nc = cfg.yaml_cfg["num_classes"]
    out, rebuilt, fresh_only = {}, [], []
    for k, v in fresh.items():
        if k not in coco:
            out[k] = v
            fresh_only.append(k)
            continue
        c = coco[k]
        if c.shape == v.shape:
            out[k] = c
        elif c.shape[0] == 80 and v.shape[0] == nc and c.shape[1:] == v.shape[1:]:
            t = v.clone()
            t[0] = c[COCO_PERSON]
            out[k] = t
            rebuilt.append(k)
        elif c.shape[0] == 81 and v.shape[0] == nc + 1 and c.shape[1:] == v.shape[1:]:
            t = v.clone()
            t[0] = c[COCO_PERSON]
            t[nc] = c[80]
            out[k] = t
            rebuilt.append(k)
        else:  # e.g. anchors generated for another input size
            out[k] = v
            fresh_only.append(k)
    torch.save({"model": out}, args.out)
    print(f"rebuilt class tensors: {len(rebuilt)} {rebuilt[:4]}...")
    print(f"kept fresh (not in COCO or other shape): {fresh_only}")


if __name__ == "__main__":
    main()
