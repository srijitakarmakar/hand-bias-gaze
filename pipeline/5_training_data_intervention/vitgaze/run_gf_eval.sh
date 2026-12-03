#!/bin/bash
# Official ViTGaze GazeFollow eval (tools/eval_on_gazefollow.py, 518 config, --use_dark_inference = val.sh), retina GPU 0.
R=vitgaze_retrain; P=${VENVS:-$HOME/venvs}/vitgaze_train/bin/python
export CUDA_VISIBLE_DEVICES=0 VITGAZE_DATA_ROOT=$R/eval_root
cd third_party/ViTGaze
for x in "$@"; do
  case $x in released) W=pretrained/gazefollow.pth;; *) W=$R/checkpoints/$x/model_final.pth;; esac
  echo "== $x ($W) $(date)"; $P -u vitgaze_retrain/eval_gf_safe.py --config_file $R/configs/gazefollow_518.py --model_weights $W --use_dark_inference 2>&1 | grep -vi warn | tail -4
done
