#!/usr/bin/env bash
# Inside the container: fine-tune D-FINE (COCO-pretrained) on the 4 ForkSafe classes.
# Usage: train_dfine.sh <n|s> <size> <epochs> <batch> [extra train.py args]
set -euo pipefail
M=$1; S=$2; E=$3; B=$4; shift 4
cd /workspace/forksafe
CFG=runs/configs/forksafe_dfine_${M}_${S}.yml
python3 scripts/detector/make_train_config.py --model "$M" --size "$S" --epochs "$E" --batch "$B" \
    --workers "${TRAIN_WORKERS:-2}" -o "$CFG"
INIT=models/dfine_${M}_coco_init4_${S}.pth
[ -s "$INIT" ] || python3 scripts/detector/make_init_ckpt.py -c "$CFG" -r models/dfine_${M}_coco.pth -o "$INIT"
cd /opt/D-FINE
case " $* " in
  *" -r "*) exec python3 train.py -c /workspace/forksafe/$CFG --use-amp --seed=0 "$@" ;;  # resume / test-only
  *) exec python3 train.py -c /workspace/forksafe/$CFG --use-amp --seed=0 -t /workspace/forksafe/$INIT "$@" ;;
esac
