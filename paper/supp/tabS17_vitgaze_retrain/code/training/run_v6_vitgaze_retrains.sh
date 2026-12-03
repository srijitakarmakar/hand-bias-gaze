#!/bin/bash
# ViTGaze retrains (trained on the training machine, checkpoints copied to vitgaze_retrain/checkpoints/<set>/model_final.pth =
# stage-2 518 final model). Same runner path as the released ViTGaze (run_models_v6.py vitgaze: 518 + DARK), only the checkpoint
# differs (VITGAZE_CKPT) and outputs are tagged vitgaze_<set>. Same sets as the Gaze-LLE retrains: 9 GWI sets, GF erasure,
# GF test, 13 object sets. Usage: bash run_v6_vitgaze_retrains.sh <set> [<set> ...]   GPU: $GPU (default 0)
cd "${HANDBIAS_ROOT:-.}"; export CUDA_VISIBLE_DEVICES=${GPU:-0}
Q=${CONDA_ENVS:-$HOME/miniconda3/envs}/qwen/bin; L=results_v6/logs/chain_vitgaze_retrains.log
PAIRS="gwi_erasure_v3:erasure_hm gwi_shift_v4:r1 gwi_shift_r2:r2 gwi_apple_ctrl:apple gwi_apple_matched:apple_matched gwi_apple_gray:apple_gray gwi_apple_scrambled:apple_scrambled gwi_gradient_h:grad_h gwi_bgpatch:bgpatch"
for o in mug plant phone; do PAIRS="$PAIRS gwi_${o}_ctrl:$o gwi_${o}_matched:${o}_matched gwi_${o}_gray:${o}_gray gwi_${o}_scrambled:${o}_scrambled"; done
PAIRS="$PAIRS gwi_noise_square:noise_square"
for S in "$@"; do
  export VITGAZE_CKPT=vitgaze_retrain/checkpoints/$S/model_final.pth VITGAZE_TAG=vitgaze_$S
  run(){ mode=$1; src=$2; out=$3; t=$(basename $out); echo "=== $VITGAZE_TAG $mode $src -> $out start $(date '+%F %T')" >> $L
    PATH="$Q:$PATH" $Q/python run_models_v6.py vitgaze $mode $src $out > results_v6/logs/${VITGAZE_TAG}_${t}.log 2>&1; echo "=== $VITGAZE_TAG $t exit $? $(date '+%F %T')" >> $L; }
  for pair in $PAIRS; do run gwi ${pair%%:*} results_v6/${pair##*:}; done
  run gf gf_erasure/jobs_erasure.csv results_v6/gf_erasure
  run gf gf_erasure/jobs_gftest_full.csv results_v6/gf_test
  echo "=== $VITGAZE_TAG ALL DONE $(date '+%F %T')" >> $L
done
