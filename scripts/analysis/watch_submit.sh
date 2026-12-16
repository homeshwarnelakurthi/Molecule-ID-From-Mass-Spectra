#!/bin/bash
# usage: watch_submit.sh <slug> <pkg-dir> <message>  -- requeue if QUEUED 30 min (max 6), then submit if COMPLETE + clean
K=homeshwarrao/$1; P=$2; M=$3; cyc=0; t0=$(date +%s)
while true; do
  s=$(kaggle kernels status $K 2>/dev/null | grep -o 'KernelWorkerStatus\.[A-Z]*')
  case "$s" in
    *QUEUED*|"") if [ $(( $(date +%s) - t0 )) -ge 1800 ] && [ $cyc -lt 6 ]; then cyc=$((cyc+1)); echo "$1 requeue $cyc $(date -u +%H:%M)"; kaggle kernels delete $K -y >/dev/null 2>&1; sleep 20; kaggle kernels push -p $P 2>&1 | tail -1; t0=$(date +%s); fi; sleep 120;;
    *RUNNING*) t0=$(date +%s); sleep 180;;
    *) break;;
  esac
done
echo "$1 $s $(date -u +%H:%M)"; O=kaggle_pkg/out_$1; mkdir -p $O; kaggle kernels output $K -p $O >/dev/null 2>&1
if [ -f $O/submission.csv ] && echo "$s" | grep -q COMPLETE && ! grep -q Traceback $O/*.log 2>/dev/null; then
  kaggle competitions submit -c enveda-CASMI26-molecule-id-mass-spectra -k $K -v 1 -f submission.csv -m "$M" 2>&1 | tail -1
else echo "$1 NOT submitted"; fi
