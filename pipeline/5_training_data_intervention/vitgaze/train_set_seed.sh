#!/bin/bash
# ViTGaze retrain, SECOND RUN: identical to train_set.sh (stock train.sh stages 1-2, 2 GPUs, stock batch, same
# len_dataset rule) except train.seed (stock config: 0) and the output root (output_seed<SEED>/). Usage: train_set_seed.sh SEED S [S ...]
# Sets run one after another. Writes output_seed<SEED>/S/FINISHED when a set ends (success or not), DONE only on full success.
SEED=$1; shift; D=vitgaze_retrain; P=${VENVS:-$HOME/venvs}/vitgaze_train/bin/python
for S in "$@"; do
  O=$D/output_seed$SEED/$S
  case $S in full) L=126000;; nohand|randomctrl) L=110886;; *) echo bad set; continue;; esac
  export CUDA_VISIBLE_DEVICES=0,1 VITGAZE_DATA_ROOT=$D/data_roots/$S
  cd $D/ViTGaze; mkdir -p $O
  echo "[$(date)] $S seed $SEED stage 1 (434), L=$L, max_iter=$((L*14/48))"
  if ! $P -u tools/train.py --config-file $D/configs/gazefollow.py --num-gpus 2 train.output_dir=$O/gazefollow train.seed=$SEED \
       train.max_iter=$((L*14/48)) train.log_period=$((L/4800)) train.checkpointer.period=$((L/48)); then
    echo "[$(date)] $S STAGE1_FAILED"; touch $O/FINISHED; continue; fi
  echo "[$(date)] $S seed $SEED stage 2 (518), max_iter=$((L/32))"
  if ! $P -u tools/train.py --config-file $D/configs/gazefollow_518.py --num-gpus 2 train.output_dir=$O/gazefollow_518 train.seed=$SEED \
       train.init_checkpoint=$O/gazefollow/model_final.pth \
       train.max_iter=$((L/32)) train.log_period=$((L/3200)) train.checkpointer.period=$((L/32)); then
    echo "[$(date)] $S STAGE2_FAILED"; touch $O/STAGE1_DONE $O/FINISHED; continue; fi
  echo "[$(date)] $S seed $SEED DONE"; touch $O/STAGE1_DONE $O/DONE $O/FINISHED
done
echo "[$(date)] ALL SETS FINISHED"
