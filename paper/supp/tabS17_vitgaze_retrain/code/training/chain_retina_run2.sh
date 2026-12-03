#!/bin/bash
# Retina follow-up for the ViTGaze SECOND RUN (mach output_seed$SEED/; seed 1 diverged, seed 2 chosen after a 70-iteration probe of seeds 0,2-6). For each set as it finishes on mach:
# Copies the stage-2 checkpoint to checkpoints/<S>_run2/, runs the official GF eval, then GWI/object/GF inference with tags vitgaze_<S>_run2.
# Log: vitgaze_retrain/logs/chain_retina_run2.log
SEED=${1:-2}; TAG=run2
R=vitgaze_retrain; E=${HANDBIAS_ROOT:-.}; L=$R/logs/chain_retina_$TAG.log
M=${GPU_HOST:?set GPU_HOST=user@host of the training machine}; D=vitgaze_retrain/output_seed$SEED
log(){ echo "[$(date '+%F %T')] $*" >> $L; }
log "chain start"
for S in nohand randomctrl full; do
  log "waiting for mach $S FINISHED"
  until ssh -o BatchMode=yes -o ConnectTimeout=20 $M "test -f $D/$S/FINISHED" 2>/dev/null; do sleep 300; done
  if ! ssh -o BatchMode=yes $M "test -f $D/$S/DONE"; then log "$S FAILED on mach (FINISHED without DONE); see mach logs"; continue; fi
  C=$R/checkpoints/${S}_$TAG; mkdir -p $C
  rsync -a $M:$D/$S/gazefollow_518/model_final.pth $M:$D/$S/gazefollow_518/config.yaml $C/ && rsync -a $M:$D/$S/gazefollow/config.yaml $C/config_stage1.yaml
  rsync -a $M:vitgaze_retrain/log_vitgaze_${S}_seed$SEED.txt $E/ 2>/dev/null
  log "$S copied ($(ls -l $C/model_final.pth | awk '{print $5}') bytes)"
  log "GF eval ${S}_$TAG start"; bash $R/run_gf_eval.sh ${S}_$TAG > $R/logs/gf_eval_${S}_$TAG.log 2>&1
  log "GF eval ${S}_$TAG end: $(grep '^|0\.' $R/logs/gf_eval_${S}_$TAG.log)"
  GPU=0 bash $E/results_v6/run_v6_vitgaze_retrains.sh ${S}_$TAG; log "GWI inference ${S}_$TAG done"
done
log "CHAIN ALL DONE"
