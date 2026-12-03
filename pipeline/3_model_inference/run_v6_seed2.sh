#!/bin/bash
# Gaze-LLE seed-2 retrains (checkpoints/*_seed1), epochs = best GF min L2 from the training logs: full 14 (0.0474), nohand 12 (0.0486).
cd "${HANDBIAS_ROOT:-.}"; export CUDA_VISIBLE_DEVICES=0 SEED1_EPOCHS="full:14,nohand:12"
G=${CONDA_ENVS:-$HOME/miniconda3/envs}/gazelle/bin/python; L=results_v6/logs/chain_seed2.log
run(){ mode=$1; src=$2; out=$3; tag=$(basename $out); echo "=== seed2 $mode $src -> $out start $(date '+%F %T')" >> $L
  $G run_models_v6.py gazelle_seed1 $mode $src $out > results_v6/logs/seed2_${tag}.log 2>&1; echo "=== seed2 $tag exit $? $(date '+%F %T')" >> $L; }
for pair in "gwi_erasure_v3 erasure_hm" "gwi_shift_v4 r1" "gwi_shift_r2 r2" "gwi_apple_ctrl apple" "gwi_apple_matched apple_matched" \
            "gwi_apple_gray apple_gray" "gwi_apple_scrambled apple_scrambled" "gwi_gradient_h grad_h" "gwi_bgpatch bgpatch"; do
  set -- $pair; run gwi $1 results_v6/$2; done
run gf gf_erasure/jobs_erasure.csv results_v6/gf_erasure
run gf gf_erasure/jobs_gftest_full.csv results_v6/gf_test
echo "=== ALL DONE $(date '+%F %T')" >> $L
