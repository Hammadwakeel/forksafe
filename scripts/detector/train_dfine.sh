#!/usr/bin/env bash
# Inside the container: fine-tune D-FINE (COCO-pretrained) on the 4 ForkSafe classes.
# Usage: train_dfine.sh <n|s> <size> <epochs> <batch> [extra train.py args]
set -euo pipefail
M=$1; S=$2; E=$3; B=$4; shift 4
cd /workspace/forksafe
CFG=runs/configs/forksafe_dfine_${M}_${S}.yml
python3 scripts/detector/make_train_config.py --model "$M" --size "$S" --epochs "$E" --batch "$B" -o "$CFG"
cd /opt/D-FINE
exec python3 train.py -c /workspace/forksafe/$CFG --use-amp --seed=0 -t /workspace/forksafe/models/dfine_${M}_coco.pth "$@"
