#!/bin/bash
# Waits for the random-removal seed-2 training (tmux train_random_seed2) to finish, picks the epoch with the best GazeFollow test
# min L2 (stock rule: the log's last line), then runs Gaze-LLE inference with that checkpoint on all GWI sets, the 13 object sets
# and GazeFollow test/erasure. GPU 1 (GPU 0 is nearly full). Log: results_v6/logs/chain_random_seed2.log
cd "${HANDBIAS_ROOT:-.}"; L=results_v6/logs/chain_random_seed2.log; G=${CONDA_ENVS:-$HOME/miniconda3/envs}/gazelle/bin/python
echo "=== waiting for training $(date '+%F %T')" >> $L
until grep -q "Completed training" log_randomctrl_seed1.txt; do sleep 60; done
E=$(grep "Completed training" log_randomctrl_seed1.txt | sed -E 's/.*epoch ([0-9]+).*/\1/'); echo "=== training done, best epoch $E $(date '+%F %T')" >> $L
grep "Completed training" log_randomctrl_seed1.txt >> $L
export CUDA_VISIBLE_DEVICES=1 SEED1_EPOCHS="randomctrl:$E"
run(){ mode=$1; src=$2; out=$3; tag=$(basename $out); echo "=== $mode $src -> $out start $(date '+%F %T')" >> $L
  $G run_models_v6.py gazelle_seed1 $mode $src $out > results_v6/logs/random_seed2_${tag}.log 2>&1; echo "=== $tag exit $? $(date '+%F %T')" >> $L; }
for pair in "gwi_erasure_v3 erasure_hm" "gwi_shift_v4 r1" "gwi_shift_r2 r2" "gwi_apple_ctrl apple" "gwi_apple_matched apple_matched" \
            "gwi_apple_gray apple_gray" "gwi_apple_scrambled apple_scrambled" "gwi_gradient_h grad_h" "gwi_bgpatch bgpatch"; do
  set -- $pair; run gwi $1 results_v6/$2; done
for o in mug plant phone; do run gwi gwi_${o}_ctrl results_v6/$o
  for v in matched gray scrambled; do run gwi gwi_${o}_$v results_v6/${o}_$v; done; done
run gwi gwi_noise_square results_v6/noise_square
run gf gf_erasure/jobs_gftest_full.csv results_v6/gf_test
run gf gf_erasure/jobs_erasure.csv results_v6/gf_erasure
echo "=== ALL DONE $(date '+%F %T')" >> $L
