#!/usr/bin/env bash
# Poll Kaggle kernels; exit as soon as any kernel reaches a terminal state or errors.
# usage: scripts/watch_kaggle.sh kernel1 kernel2 ... ; env INTERVAL (s, default 300), MAXH (hours, default 8)
export PYTHONIOENCODING=utf-8
INTERVAL=${INTERVAL:-300}; MAXH=${MAXH:-8}; end=$(( $(date +%s) + MAXH*3600 ))
declare -A last
while [ "$(date +%s)" -lt "$end" ]; do
  for k in "$@"; do
    s=$(kaggle kernels status "$k" 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z_]*\|[45][0-9][0-9] Client Error[^"]*' | head -1)
    [ -z "$s" ] && s="UNKNOWN"
    if [ "${last[$k]}" != "$s" ]; then echo "$(date '+%H:%M') $k -> $s"; last[$k]=$s; fi
    case "$s" in *COMPLETE*|*ERROR*|*CANCEL*|*Client\ Error*) echo "TERMINAL $k $s"; exit 0;; esac
  done
  sleep "$INTERVAL"
done
echo "WATCH TIMEOUT after ${MAXH}h"
