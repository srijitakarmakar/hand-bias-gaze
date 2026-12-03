#!/bin/bash
cd "${HANDBIAS_ROOT:-.}"; export CUDA_VISIBLE_DEVICES=0; Q=${CONDA_ENVS:-$HOME/miniconda3/envs}/qwen/bin; L=results_v6/logs/chain_ga_native.log
for pair in "gwi_erasure_v3 erasure_hm" "gwi_shift_v4 r1" "gwi_shift_r2 r2" "gwi_apple_ctrl apple" "gwi_apple_matched apple_matched" \
            "gwi_apple_gray apple_gray" "gwi_apple_scrambled apple_scrambled" "gwi_gradient_h grad_h" "gwi_bgpatch bgpatch"; do
  set -- $pair; PATH="$Q:$PATH" $Q/python gazeanywhere_native_centre.py $1 results_v6/$2 > results_v6/logs/ga_native_$2.log 2>&1; echo "=== $2 exit $? $(date '+%T')" >> $L; done
echo "=== ALL DONE $(date '+%T')" >> $L
