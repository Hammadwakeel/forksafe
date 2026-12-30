#!/usr/bin/env bash
# Host-side orchestrator (tegrastats is a host tool): NVDEC scaling 1..13 streams in the ForkSafe container.
# Usage: scripts/jetson/decode_bench.sh <out_dir> [image]
set -euo pipefail
OUT=${1:?out dir}; IMAGE=${2:-forksafe:jetson}; SECS=${SECS:-30}; WARM=${WARM:-5}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$OUT"
sudo nvpmodel -q > "$OUT/nvpmodel.txt" 2>&1 || true
NAME=forksafe-decode-bench
sudo docker rm -f "$NAME" >/dev/null 2>&1 || true
sudo docker run -d --rm --runtime nvidia --name "$NAME" -v "$REPO/data:/data:ro" -v "$REPO/scripts:/bench:ro" \
    "$IMAGE" sleep infinity >/dev/null
trap 'sudo docker rm -f "$NAME" >/dev/null 2>&1 || true' EXIT
for cfg in "max:0:" "realtime:1:" "max_vic960:0:960x544"; do
  IFS=: read -r MODE SYNC VIC <<< "$cfg"
  for N in $(seq 1 13); do
    TLOG="$OUT/tegrastats_${MODE}_${N}.log"
    rm -f "$TLOG"
    # root tegrastats is needed for the NVDEC / VIC / EMC fields
    sudo tegrastats --interval 500 --logfile "$TLOG" &
    TP=$!
    sudo docker exec "$NAME" python3 /bench/jetson/decode_bench.py --streams "$N" --sync "$SYNC" \
        --seconds "$SECS" --warmup "$WARM" ${VIC:+--vic $VIC} 2>/dev/null | grep '^{' \
        | sed "s/^{/{\"mode\": \"$MODE\", /" >> "$OUT/decode_bench.jsonl"
    # sudo does not relay a signal sent from its own process group: kill the tegrastats child itself
    sudo pkill -x -f "tegrastats --interval 500 --logfile $TLOG" 2>/dev/null || true
    wait $TP 2>/dev/null || true
    sudo chown "$(id -u):$(id -g)" "$TLOG"
    tail -1 "$OUT/decode_bench.jsonl"
    sleep 3
  done
done
