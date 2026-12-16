#!/bin/bash
# usage: wait_scores.sh <id> [<id> ...] -- exits when any listed submission is no longer PENDING, printing all finished ones
while true; do
  out=$(kaggle competitions submissions -c enveda-CASMI26-molecule-id-mass-spectra 2>/dev/null); done_=""
  for id in "$@"; do l=$(echo "$out" | grep "^$id"); echo "$l" | grep -q PENDING || done_="$done_ $id:$(echo "$l" | tr -s ' ' | grep -o 'SubmissionStatus\.[A-Z]* *[0-9.]*' | sed 's/SubmissionStatus\.//')"; done
  [ -n "$done_" ] && { echo "$done_ $(date -u +%H:%M)"; exit 0; }; sleep 300
done
