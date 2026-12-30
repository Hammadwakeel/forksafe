#!/usr/bin/env bash
# Inside the container, after a fine-tune finished: export the fine-tuned D-FINE at each input size, build a
# TensorRT FP16 engine (batch 1..4, accuracy only; latency = the COCO engines of the same architecture), evaluate
# per class with pycocotools on val (training cameras) and val_holdout (held-out cameras).
# Usage: finetuned_pipeline.sh <n|s>   env: SIZES ("640 800 960"), CK (checkpoint), TRT_WS_MB (1024)
set -uo pipefail
M=$1
cd /workspace/forksafe
RUN=runs/forksafe_dfine_${M}_640
CFG=runs/configs/forksafe_dfine_${M}_640.yml
if [ -z "${CK:-}" ]; then
  for c in best_stg2.pth best_stg1.pth last.pth; do [ -s "$RUN/$c" ] && CK=$RUN/$c && break; done
fi
echo "checkpoint: $CK"
OUT=results/raw/detector/finetune
mkdir -p "$OUT"
for S in ${SIZES:-640 800 960}; do
  ONNX=models/ft_dfine_${M}_${S}.onnx
  ENGINE=models/ft_dfine_${M}_${S}_fp16.engine
  [ -s "$ONNX" ] || python3 scripts/detector/export_dfine.py -c "$CFG" -r "$CK" --size "$S" --num-classes 4 -o "$ONNX" \
    || { echo "export failed at $S"; continue; }
  if [ ! -s "$ENGINE" ]; then
    /usr/src/tensorrt/bin/trtexec --onnx="$ONNX" --fp16 --saveEngine="$ENGINE" \
      --memPoolSize=workspace:${TRT_WS_MB:-1024} \
      --minShapes=images:1x3x${S}x${S},orig_target_sizes:1x2 \
      --optShapes=images:4x3x${S}x${S},orig_target_sizes:4x2 \
      --maxShapes=images:4x3x${S}x${S},orig_target_sizes:4x2 > "$OUT/ft_dfine_${M}_${S}_build.log" 2>&1 \
      || { echo "build failed at $S"; continue; }
  fi
  for SPLIT in val val_holdout; do
    python3 scripts/detector/eval_trt.py --engine "$ENGINE" --ann data/det/$SPLIT.json --images data/det/images \
      --size "$S" --batch 4 --label-map identity --out "$OUT/dfine_${M}_ft_${S}_${SPLIT}"
  done
done
echo "pipeline done"
