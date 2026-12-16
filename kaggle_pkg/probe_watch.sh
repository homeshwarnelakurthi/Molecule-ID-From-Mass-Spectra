#!/usr/bin/env bash
# Leaderboard-probe watcher: push when a GPU slot is free, delete + re-push after ~30 min QUEUED (max 6 cycles),
# smoke-check PubChem probes, submit each with its pre-registered message. State in probe_state/<p>.{pushed,q,cyc,done}.
cd "$(dirname "$0")"
C=enveda-CASMI26-molecule-id-mass-spectra
S=probe_state; mkdir -p $S
msg() { case $1 in
  a090) echo "A090: E2A with Engine-2 fusion ALPHA 0.9 (was 0.6). Pre-registered: 0.470 (range 0.455-0.485).";;
  a035) echo "A035: E2A with Engine-2 fusion ALPHA 0.35 (was 0.6). Pre-registered: 0.468 (range 0.453-0.483).";;
  pc10r) echo "PC10R: E2A + PubChem extension K10 + rankers on PubChem-inclusive rows. Pre-registered: 0.462 (range 0.445-0.480).";;
  e2r) echo "E2R: E2A with Engine-2 rankers trained on the PubChem-inclusive rows (e2p), no PubChem pool extension. Pre-registered: 0.478 (range 0.462-0.494).";;
  pcf10r) echo "PCF10R: E2A + PubChem K100 kept out of the first 10 Engine-2 positions + PubChem-inclusive rows. Pre-registered: 0.458 (range 0.440-0.475).";;
  e2v) echo "E2V: eligible E2A - our Engine 2 + our ext-lib + our VT tier (vt-own), FR 3-25 off; no asset without build code. Pre-registered: 0.452 (range 0.435-0.470).";;
  e2vl) echo "E2VL: E2V with VT rank-1 inserts locked (c1 99). Pre-registered: 0.450 (range 0.433-0.468).";;
esac; }
PROBES="$*"
while true; do
  left=0
  for p in $PROBES; do
    [ -f $S/$p.done ] && continue; left=1
    K=homeshwarrao/casmi26-exp356-$p
    if [ ! -f $S/$p.pushed ]; then
      r=$(kaggle kernels push -p exp356_$p 2>&1 | grep -v Warning | tail -1)
      if echo "$r" | grep -q successfully; then touch $S/$p.pushed; echo 0 > $S/$p.q; echo "$(date -u +%H:%M) pushed $p"; fi
      continue
    fi
    st=$(kaggle kernels status $K 2>&1 | grep -oE "RUNNING|QUEUED|COMPLETE|ERROR|CANCEL[A-Z_]*" | head -1)
    echo "$(date -u +%H:%M) $p $st"
    q=$(cat $S/$p.q 2>/dev/null || echo 0); cyc=$(cat $S/$p.cyc 2>/dev/null || echo 0)
    if [ "$st" = QUEUED ]; then q=$((q + 5)); else q=0; fi; echo $q > $S/$p.q
    if [ $q -ge 30 ] && [ $cyc -lt 6 ]; then
      kaggle kernels delete $K -y >/dev/null 2>&1; sleep 20; rm -f $S/$p.pushed; echo $((cyc + 1)) > $S/$p.cyc
      echo "$(date -u +%H:%M) $p re-queue cycle $((cyc + 1))"; continue
    fi
    if [ "$st" = ERROR ] || [ "${st:0:6}" = CANCEL ]; then echo "$p FAILED"; touch $S/$p.done; continue; fi
    [ "$st" = COMPLETE ] || continue
    case $p in pc*)
      O=out_casmi26-exp356-$p; mkdir -p $O
      for t in 1 2 3; do timeout 300 kaggle kernels output $K -p $O --file-pattern "submission" >/dev/null 2>&1
        [ -f $O/submission_pipeline.log ] && [ -f $O/submission.csv ] && break; sleep 30; done
      n=$(wc -l < $O/submission.csv 2>/dev/null)
      if ! { grep -aq "PC: pool" $O/submission_pipeline.log && ! grep -aqE "Traceback|extension failed" $O/submission_pipeline.log && [ "$n" = 401 ]; }; then
        echo "$p SMOKE_NOT_CLEAN"; touch $S/$p.done; continue; fi;;
    e2v*)
      O=out_casmi26-exp356-$p; mkdir -p $O
      for t in 1 2 3 4 5 6; do timeout 300 kaggle kernels output $K -p $O --file-pattern "^submission\.csv|^submission_pipeline\.log|^casmi26-exp356-$p\.log" >/dev/null 2>&1
        [ -f $O/submission_pipeline.log ] && [ -f $O/submission.csv ] && [ -f $O/casmi26-exp356-$p.log ] && break; sleep 300; done
      n=$(wc -l < $O/submission.csv 2>/dev/null)
      if ! { grep -aq "vt-own" $O/casmi26-exp356-$p.log && grep -aq "VT OVERLAY" $O/casmi26-exp356-$p.log && ! grep -aqE "Traceback" $O/submission_pipeline.log && [ "$n" = 401 ]; }; then
        echo "$p SMOKE_NOT_CLEAN"; touch $S/$p.done; continue; fi;;
    esac
    kaggle competitions submit -c $C -k $K -v 1 -f submission.csv -m "$(msg $p)" 2>&1 | grep -v Warning
    touch $S/$p.done
  done
  [ $left = 0 ] && { echo ALLDONE; break; }
  sleep 300
done
