#!/bin/bash
# Gaze inference on the 13 new object sets (make_object_ctrl.py): mug/plant/phone x {ctrl, matched, gray,
# scrambled} + noise_square. Uses run_models_v6.py unchanged. GPU 1 by default. New output folders only (results_v6/<obj>[_<var>]).
# Usage: bash results_v6/run_v6_objects.sh <phase>
#   gazelle_page : Gaze-LLE (baseline + nohand/full/randomctrl retrains) and PAGE (S/B/H+)
#   seed1        : Gaze-LLE seed-1 retrains; needs SEED1_EPOCHS="full:E,nohand:E"
#   others       : Chong, ViTGaze, GazeAnywhere, Sharingan
# Chain log: results_v6/logs/chain_objects.log
cd "${HANDBIAS_ROOT:-.}"; export CUDA_VISIBLE_DEVICES=${GPU:-1}
Q=${CONDA_ENVS:-$HOME/miniconda3/envs}/qwen/bin; G=${CONDA_ENVS:-$HOME/miniconda3/envs}/gazelle/bin/python; P=third_party/PAGE/.venv/bin/python; S=${VENVS:-$HOME/venvs}/sharingan/bin/python3
L=results_v6/logs/chain_objects.log; mkdir -p results_v6/logs/objects
run(){ g=$1; src=$2; out=$3; py=$4; tag=$(basename $out); echo "=== $g $src -> $out start $(date '+%F %T')" >> $L
  PATH="$Q:$PATH" $py run_models_v6.py $g gwi $src $out > results_v6/logs/objects/${g}_${tag}.log 2>&1; echo "=== $g $tag exit $? $(date '+%F %T')" >> $L; }
PAIRS=""
for o in mug plant phone; do PAIRS="$PAIRS gwi_${o}_ctrl:$o gwi_${o}_matched:${o}_matched gwi_${o}_gray:${o}_gray gwi_${o}_scrambled:${o}_scrambled"; done
PAIRS="$PAIRS gwi_noise_square:noise_square"
for pair in $PAIRS; do
  src=${pair%%:*}; out=results_v6/${pair##*:}
  case $1 in
    gazelle_page) run gazelle $src $out $G; run page $src $out $P ;;
    seed1)        [ -n "$SEED1_EPOCHS" ] || { echo "SEED1_EPOCHS not set" >> $L; exit 1; }; run gazelle_seed1 $src $out $G ;;
    others)       run chong $src $out $G; run vitgaze $src $out $Q/python; run gazeanywhere $src $out $Q/python; run sharingan $src $out $S ;;
    *) echo "unknown phase $1"; exit 1 ;;
  esac
done
echo "=== PHASE $1 ALL DONE $(date '+%F %T')" >> $L
