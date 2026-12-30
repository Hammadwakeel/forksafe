#!/usr/bin/env bash
# Host side: fine-tune D-FINE in the container with memory guards.
# Usage: run_train.sh <n|s> <size> <epochs> <batch> <workers> [tag] [extra train.py args, e.g. -r <ckpt> / --test-only]
set -euo pipefail
M=$1; S=$2; E=$3; B=$4; W=${5:-2}; TAG=${6:-}; shift $(( $# < 6 ? $# : 6 ))
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO"
NAME=forksafe-train-${M}${S}${TAG:+-$TAG}
mkdir -p logs runs
sudo docker rm -f "$NAME" >/dev/null 2>&1 || true
sudo docker run -d --rm --runtime nvidia --name "$NAME" --memory=${MEM_LIMIT:-3500m} --memory-swap=${MEM_LIMIT:-3500m} --shm-size=1g \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e TRAIN_WORKERS="$W" \
  -v "$REPO/models:/workspace/forksafe/models" -v "$REPO/data:/workspace/forksafe/data" \
  -v "$REPO/runs:/workspace/forksafe/runs" -v "$REPO/scripts:/workspace/forksafe/scripts" \
  forksafe:jetson bash scripts/detector/train_dfine.sh "$M" "$S" "$E" "$B" "$@" >/dev/null
nohup bash scripts/jetson/mem_watchdog.sh "$NAME" 900 "logs/${NAME}_watchdog.log" >/dev/null 2>&1 &
nohup sudo docker logs -f "$NAME" > "logs/${NAME}.log" 2>&1 &
echo "started $NAME; log logs/${NAME}.log"
