#!/usr/bin/env bash
# Inside the container (repo at /workspace/forksafe, mounted models/ data/ results/):
# export D-FINE N/S COCO at each size -> TRT FP16 -> trtexec latency b=1/4/8/13 -> zero-shot person AP (val).
set -uo pipefail
cd /workspace/forksafe
R=results/raw/detector; mkdir -p "$R"
for S in ${SIZES:-640 960 800}; do
  for M in ${MODELS:-n s}; do
    ONNX=models/dfine_${M}_coco_${S}.onnx
    [ -s "$ONNX" ] || python3 scripts/detector/export_dfine.py -c /opt/D-FINE/configs/dfine/dfine_hgnetv2_${M}_coco.yml \
        -r models/dfine_${M}_coco.pth --size "$S" -o "$ONNX" || continue
    [ -n "${SKIP_BENCH:-}" ] || bash scripts/detector/build_and_bench.sh "$ONNX" "$S" "$R/trt" || continue
    [ -n "${SKIP_EVAL:-}" ] && continue
    for SPLIT in val val_holdout; do
      python3 scripts/detector/eval_trt.py --engine "${ONNX%.onnx}_fp16.engine" --ann data/det/$SPLIT.json \
          --images data/det/images --size "$S" --label-map coco-person --out "$R/zeroshot/dfine_${M}_${S}_${SPLIT}"
    done
  done
done
