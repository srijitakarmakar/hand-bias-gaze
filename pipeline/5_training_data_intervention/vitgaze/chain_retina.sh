#!/bin/bash
# Overnight chain on retina (tmux vitgaze_chain).
#  1. GF test eval (official, 518 + DARK): waits for the eval started at 13:39 (released, nohand, randomctrl) to end, then reruns
#     any of the three that has no result line (e.g. if that process was killed).
#  2. GWI/object/GF inference for nohand + randomctrl (run_v6_vitgaze_retrains.sh, GPU 0) -- started in parallel by tmux
#     vitgaze_gwi (small memory), not here.
#  3. full: wait for mach output/full/DONE, copy checkpoint + configs + log, GF eval, then GWI/object/GF inference.
# Log: vitgaze_retrain/logs/chain_retina.log
R=vitgaze_retrain; E=${HANDBIAS_ROOT:-.}; L=$R/logs/chain_retina.log
M=${GPU_HOST:?set GPU_HOST=user@host of the training machine}; D=vitgaze_retrain
log(){ echo "[$(date '+%F %T')] $*" >> $L; }
has_result(){ awk -v x="== $1 " 'index($0,x)==1{f=1;next} /^== /{f=0} f&&/^\|0\./{ok=1} END{exit !ok}' $R/logs/gf_eval*.log 2>/dev/null; }
evalone(){ log "GF eval $1 start"; bash $R/run_gf_eval.sh $1 > $R/logs/gf_eval_$1.log 2>&1; log "GF eval $1 end: $(grep '^|0\.' $R/logs/gf_eval_$1.log)"; }

log "chain start"
while ps -eo args | grep -v grep | grep -v "bash -c" | grep -q "run_gf_eval\.sh released nohand randomctrl"; do sleep 60; done
log "first eval run ended"
for x in released nohand randomctrl; do has_result $x && log "GF eval $x already done" || evalone $x; done

log "waiting for mach full DONE"
until ssh -o BatchMode=yes -o ConnectTimeout=20 $M "test -f $D/output/full/FINISHED" 2>/dev/null; do sleep 300; done
if ssh -o BatchMode=yes $M "test -f $D/output/full/DONE"; then
  mkdir -p $R/checkpoints/full
  rsync -a $M:$D/output/full/gazefollow_518/model_final.pth $M:$D/output/full/gazefollow_518/config.yaml $R/checkpoints/full/
  rsync -a $M:$D/output/full/gazefollow/config.yaml $R/checkpoints/full/config_stage1.yaml
  rsync -a $M:$D/log_vitgaze_full.txt $M:$D/log_vitgaze_nohand.txt $M:$D/log_vitgaze_randomctrl.txt $E/
  log "full copied ($(ls -l $R/checkpoints/full/model_final.pth | awk '{print $5}') bytes)"
  evalone full
  log "GWI inference full: waiting for vitgaze_gwi (nohand, randomctrl) to finish"
  while tmux has-session -t vitgaze_gwi 2>/dev/null; do sleep 120; done
  GPU=0 bash $E/results_v6/run_v6_vitgaze_retrains.sh full; log "GWI inference full done"
else
  log "full FAILED on mach (FINISHED without DONE); see mach log_vitgaze_full.txt"
fi
log "CHAIN ALL DONE"
