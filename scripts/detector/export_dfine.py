#!/usr/bin/env python3
"""Export a D-FINE checkpoint (model + deploy postprocessor) to ONNX with a dynamic batch at a chosen size.

Runs inside the ForkSafe container (D-FINE at $DFINE_ROOT). Unlike D-FINE's stock exporter this sets the
input size (eval_spatial_size, which fixes the decoder anchors) and simplifies with onnxslim.
Inputs: images [N, 3, S, S] float32 RGB in [0, 1] (plain resize, no normalisation), orig_target_sizes [N, 2]
(w, h). Outputs: labels [N, 300], boxes [N, 300, 4] (xyxy in original pixels), scores [N, 300].
"""

import argparse
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.environ.get("DFINE_ROOT", "/opt/D-FINE"))
from src.core import YAMLConfig  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("-r", "--weights", required=True)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--num-classes", type=int, default=None, help="override (fine-tuned models)")
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()
    kw = {"eval_spatial_size": [args.size, args.size]}
    if args.num_classes:
        kw["num_classes"] = args.num_classes
    cfg = YAMLConfig(args.config, **kw)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    ckpt = torch.load(args.weights, map_location="cpu")
    state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
    # anchors / valid_mask are buffers generated from eval_spatial_size: keep the model's own at other sizes
    own = cfg.model.state_dict()
    state = {
        k: v
        for k, v in state.items()
        if not (
            k in own
            and own[k].shape != v.shape
            and "anchors" in k
            or k in own
            and own[k].shape != v.shape
            and "valid_mask" in k
        )
    }
    missing, unexpected = cfg.model.load_state_dict(state, strict=False)
    assert all("anchors" in k or "valid_mask" in k for k in missing), missing
    assert not unexpected, unexpected

    class Deploy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = cfg.model.deploy()
            self.post = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            return self.post(self.model(images), orig_target_sizes)

    m = Deploy().eval()
    # trace with batch > 1 so no batch-1 shape is baked into the graph (dynamic batch in TensorRT)
    x = torch.rand(4, 3, args.size, args.size)
    sz = torch.tensor([[1920, 1080]] * 4)
    with torch.no_grad():
        m(x, sz)
        torch.onnx.export(
            m,
            (x, sz),
            args.out,
            input_names=["images", "orig_target_sizes"],
            output_names=["labels", "boxes", "scores"],
            dynamic_axes={"images": {0: "N"}, "orig_target_sizes": {0: "N"}},
            opset_version=17,
            do_constant_folding=True,
        )
    import onnx
    import onnxslim

    model = onnxslim.slim(onnx.load(args.out))
    onnx.checker.check_model(model)
    onnx.save(model, args.out)
    print(f"exported {args.out} size={args.size} params={sum(p.numel() for p in m.parameters()) / 1e6:.2f}M")


if __name__ == "__main__":
    main()
