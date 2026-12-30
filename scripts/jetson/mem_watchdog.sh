#!/usr/bin/env bash
# Kill a container when host MemAvailable falls below a threshold (protects other services on shared Jetsons:
# GPU memory is unified with system RAM and is not covered by the container's cgroup limit).
# Usage: mem_watchdog.sh <container> [min_available_mb=900] [log]
NAME=$1; MIN=${2:-900}; LOG=${3:-/dev/stdout}
while sudo docker ps -q --filter "name=^${NAME}$" | grep -q .; do
  AVAIL=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  if [ "$AVAIL" -lt "$MIN" ]; then
    echo "$(date -Is) MemAvailable ${AVAIL} MB < ${MIN} MB: killing ${NAME}" >> "$LOG"
    sudo docker kill "$NAME" >/dev/null 2>&1
    break
  fi
  sleep 1
done
