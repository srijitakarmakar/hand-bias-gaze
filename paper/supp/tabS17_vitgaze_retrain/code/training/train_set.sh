#!/bin/bash
# One ViTGaze retrain = stock train.sh stages 1-2 (2 GPUs, stock batch) on split S. Usage: train_set.sh S [WAIT_FOR_SET]
# Only DATA_ROOT, output_dir, stage-2 init_checkpoint and the len_dataset-derived iteration counts differ between sets.
# len_dataset rule: full = stock 126000; nohand/randomctrl = round(126000 * 109210/124095) = 110886 (same number of passes).
# Writes output/S/FINISHED when it ends (success or not) so the next set starts; output/S/DONE only on full success.
S=$1; WAIT=$2; D=vitgaze_retrain; P=${VENVS:-$HOME/venvs}/vitgaze_train/bin/python; O=$D/output/$S
if [ -n "$WAIT" ]; then echo "[$(date)] waiting for $WAIT"; until [ -f $D/output/$WAIT/FINISHED ]; do sleep 60; done; fi
until [ -f $D/output/SMOKE_OK ] || [ -f $D/output/SMOKE_FAILED ]; do sleep 60; done
[ -f $D/output/SMOKE_FAILED ] && { echo "[$(date)] smoke test failed; not training"; mkdir -p $O; touch $O/FINISHED; exit 1; }
case $S in full) L=126000;; nohand|randomctrl) L=110886;; *) echo bad set; exit 1;; esac
export CUDA_VISIBLE_DEVICES=0,1 VITGAZE_DATA_ROOT=$D/data_roots/$S
cd $D/ViTGaze; mkdir -p $O
echo "[$(date)] $S stage 1 (434), L=$L, max_iter=$((L*14/48))"
$P -u tools/train.py --config-file $D/configs/gazefollow.py --num-gpus 2 train.output_dir=$O/gazefollow \
   train.max_iter=$((L*14/48)) train.log_period=$((L/4800)) train.checkpointer.period=$((L/48)) \
   || { echo "[$(date)] STAGE1_FAILED"; touch $O/FINISHED; exit 1; }
if [ -f $D/output/SKIP_STAGE2 ]; then echo "[$(date)] stage 2 skipped (did not fit in smoke test; needs the user's decision)"; touch $O/STAGE1_DONE $O/FINISHED; exit 0; fi
echo "[$(date)] $S stage 2 (518), max_iter=$((L/32))"
$P -u tools/train.py --config-file $D/configs/gazefollow_518.py --num-gpus 2 train.output_dir=$O/gazefollow_518 \
   train.init_checkpoint=$O/gazefollow/model_final.pth \
   train.max_iter=$((L/32)) train.log_period=$((L/3200)) train.checkpointer.period=$((L/32)) \
   || { echo "[$(date)] STAGE2_FAILED"; touch $O/STAGE1_DONE $O/FINISHED; exit 1; }
echo "[$(date)] $S DONE"; touch $O/STAGE1_DONE $O/DONE $O/FINISHED
