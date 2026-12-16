#!/bin/bash
# wait_kernels.sh <slug>... : poll until every kernel is COMPLETE/ERROR/CANCEL (CLI errors tolerated), download outputs
# to kaggle_pkg/out_<slug>. Exits when all are done.
cd "/d/Enveda CASMI 2026"
declare -A done
while :; do
  left=0
  for k in "$@"; do
    [ -n "${done[$k]}" ] && continue
    s=$(kaggle kernels status homeshwarrao/$k 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z_]*' | cut -d. -f2)
    case "$s" in
      COMPLETE|ERROR|CANCEL*) done[$k]=$s; echo "$(date -u +%H:%M) $k $s"
        kaggle kernels output homeshwarrao/$k -p kaggle_pkg/out_$k -o >/dev/null 2>&1; echo "  downloaded";;
      *) left=$((left+1));;
    esac
  done
  [ $left -eq 0 ] && break
  sleep 300
done
echo ALLDONE
