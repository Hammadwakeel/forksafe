#!/usr/bin/env bash
# Inside the container: ONNX -> TensorRT FP16 engine (dynamic batch 1..13), then trtexec latency per batch.
# Usage: build_and_bench.sh <onnx> <size> <out_dir> [batches]
set -euo pipefail
ONNX=$1; S=$2; OUT=$3; BATCHES=${4:-"1 4 8 13"}
TRTEXEC=/usr/src/tensorrt/bin/trtexec
NAME=$(basename "$ONNX" .onnx)
ENGINE=${ONNX%.onnx}_fp16.engine
mkdir -p "$OUT"
if [ ! -s "$ENGINE" ]; then
  $TRTEXEC --onnx="$ONNX" --fp16 --saveEngine="$ENGINE" --memPoolSize=workspace:${TRT_WS_MB:-2048} \
    --minShapes=images:1x3x${S}x${S},orig_target_sizes:1x2 \
    --optShapes=images:8x3x${S}x${S},orig_target_sizes:8x2 \
    --maxShapes=images:13x3x${S}x${S},orig_target_sizes:13x2 > "$OUT/${NAME}_build.log" 2>&1
fi
for B in $BATCHES; do
  $TRTEXEC --loadEngine="$ENGINE" --shapes=images:${B}x3x${S}x${S},orig_target_sizes:${B}x2 \
    --warmUp=2000 --duration=20 --avgRuns=100 > "$OUT/${NAME}_b${B}.log" 2>&1
  echo "$NAME b=$B $(grep -E 'Throughput:|GPU Compute Time:|Latency:' "$OUT/${NAME}_b${B}.log" | sed 's/.*\] //' | tr '\n' ' ')"
done
