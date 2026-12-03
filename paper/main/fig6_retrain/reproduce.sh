#!/bin/bash
# Re-run the unmodified generating scripts against this folder's data/ (outputs -> output/).
cd "$(dirname "$0")"
# 1. ViTGaze retrains: per-placement pull on the moved hand (Fig. 6d input). Writes output/gradient_hand_per_position_vitgaze.csv;
#    compare with data/results_v6/analysis/final/gradient_hand_per_position_vitgaze.csv (used by step 2).
python ../../_build/reproduce.py . code/vitgaze_gradient_retrain.py
cmp output/gradient_hand_per_position_vitgaze.csv data/results_v6/analysis/final/gradient_hand_per_position_vitgaze.csv && echo "ViTGaze pulls: identical"
# 2. Fig. 6, paper version (a, b; c Gaze-LLE and d ViTGaze retrains, each the mean of two runs) -> output/fig_retrain_mean.pdf
python ../../_build/reproduce.py . code/make_main_figs.py retrain_mean
# 3. per-run Gaze-LLE-only version (Overleaf snapshot 11-13) -> output/fig_retrain.pdf
python ../../_build/reproduce.py . code/make_main_figs.py retrain
