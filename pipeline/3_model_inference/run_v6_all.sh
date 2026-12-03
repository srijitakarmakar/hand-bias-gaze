#!/bin/bash
# Official-preprocessing runs (run_models_v6.py). tmux session: v6. Chain log: results_v6/logs/chain.log. New folders only.
# 1) GazeFollow-test hand erasure, all gaze models  2) GWI sets: chong, vitgaze, gazeanywhere (gazelle/page unchanged vs v5)
# 3) GazeFollow test benchmark (4,782), all models. Sharingan on GWI: run_v6_sharingan_gwi.sh (needs head detections).
cd "${HANDBIAS_ROOT:-.}"; export CUDA_VISIBLE_DEVICES=${GPU:-0}
Q=${CONDA_ENVS:-$HOME/miniconda3/envs}/qwen/bin; G=${CONDA_ENVS:-$HOME/miniconda3/envs}/gazelle/bin/python; P=third_party/PAGE/.venv/bin/python; S=${VENVS:-$HOME/venvs}/sharingan/bin/python3
L=results_v6/logs/chain.log
run(){ g=$1; mode=$2; src=$3; out=$4; py=$5; tag=$(basename $out); echo "=== $g $mode $src -> $out start $(date '+%F %T')" >> $L
  PATH="$Q:$PATH" $py run_models_v6.py $g $mode $src $out > results_v6/logs/${g}_${tag}.log 2>&1; echo "=== $g $tag exit $? $(date '+%F %T')" >> $L; }
for g in gazelle chong; do run $g gf gf_erasure/jobs_erasure.csv results_v6/gf_erasure $G; done
run page gf gf_erasure/jobs_erasure.csv results_v6/gf_erasure $P
for g in vitgaze gazeanywhere; do run $g gf gf_erasure/jobs_erasure.csv results_v6/gf_erasure $Q/python; done
run sharingan gf gf_erasure/jobs_erasure.csv results_v6/gf_erasure $S
for pair in "gwi_erasure_v3 erasure_hm" "gwi_shift_v4 r1" "gwi_shift_r2 r2" "gwi_apple_ctrl apple" "gwi_apple_matched apple_matched" \
            "gwi_apple_gray apple_gray" "gwi_apple_scrambled apple_scrambled" "gwi_gradient_h grad_h" "gwi_bgpatch bgpatch"; do
  set -- $pair; run chong gwi $1 results_v6/$2 $G; run vitgaze gwi $1 results_v6/$2 $Q/python; run gazeanywhere gwi $1 results_v6/$2 $Q/python
done
for g in gazelle chong; do run $g gf gf_erasure/jobs_gftest_full.csv results_v6/gf_test $G; done
run page gf gf_erasure/jobs_gftest_full.csv results_v6/gf_test $P
for g in vitgaze gazeanywhere; do run $g gf gf_erasure/jobs_gftest_full.csv results_v6/gf_test $Q/python; done
run sharingan gf gf_erasure/jobs_gftest_full.csv results_v6/gf_test $S
echo "=== ALL DONE $(date '+%F %T')" >> $L
