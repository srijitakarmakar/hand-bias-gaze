# Table S17. ViTGaze released and retrained on each training set (and the ViTGaze rows of Table S8)

LaTeX: `table.tex` (`\label{tab:supp-vitgaze}`) and `table_S8_vitgaze_rows.tex` (the ViTGaze rows of Table S8).

## What was done

- **Training sets:** the same three lists as the Gaze-LLE retrains (`splits/{full,nohand,randomctrl}/train_annotations_release.txt`; 125,557 / 110,601 / 110,601 rows).
- **Recipe:** ViTGaze's released `train.sh`, two stages: `code/training/gazefollow.py` (434 px, 14 epochs from DINOv2 ViT-S, batch 48, lr 1e-4) then
  `code/training/gazefollow_518.py` (518 px, 1 epoch from stage 1). 2 GPUs. `len_dataset` (and so the iteration count) scaled to each
  training set: full 126,000 (stock), no-hand / random 110,886 (= 126,000 x 109,210 / 124,095 heads). Launch scripts: `code/training/train_set.sh`
  (run 1, seed 0 = stock config) and `code/training/train_set_seed.sh` (run 2, `train.seed=2`; only differences: seed and output folder).
  The configs saved with each checkpoint are in `data/checkpoint_configs/<set>[_run2]/`.
- **Checkpoint:** the final model of stage 2 (ViTGaze's released `tools/train.py` has its EvalHook commented out - `code/training/ViTGaze_tools_train.py`
  line 70 - and the released checkpoint is the stage-2 final model). No selection on any test set.
- **Seeds:** seed 1 diverged (loss NaN at iteration 341; `data/log_vitgaze_nohand_seed1_DIVERGED.txt`).
- **GazeFollow evaluation:** ViTGaze's official `tools/eval_on_gazefollow.py` (518 px, DARK) via `code/training/run_gf_eval.sh` + `eval_gf_safe.py`; logs `data/gf_eval_*.log` (`*_run2` = run 2).
- **GWI / object / GazeFollow inference:** `run_models_v6.py vitgaze ...` with `VITGAZE_CKPT` / `VITGAZE_TAG` set, via
  `code/training/run_v6_vitgaze_retrains.sh <set>`; outputs `results_v6/<set>/points_vitgaze_<tag>.csv` and `heatmaps_vitgaze_<tag>.npz`
  (tags `vitgaze_{full,nohand,randomctrl}` = run 1, `..._run2` = run 2).

## Where the numbers come from

- `code/vitgaze_retrain_analysis.py` -> `data/vitgaze_gwi.csv`: GWI on hand (point, heatmap), erasure (re-pasted -> erased, McNemar / Wilcoxon),
  moved away held / empty (round 2, McNemar), hand and scrambled apple at the 156 placements. It imports the helpers of `reanalysis_v6.py`
  (copied in `code/`), so every definition is the one used for Tables 1, 2, S6, S7 and S16. Point = cell center of ViTGaze's native 296x296 map.
- `code/analyze_variants_v6_vitgaze.py` -> `data/variants_vitgaze/regression.csv`: the Table S8 regression (hand vs equally salient scrambled apple),
  `analyze_variants_v6.py` with only the model list (the seven ViTGaze models), the output folder, and the ViTGaze read-out generalized to the retrain
  tags changed. 3,926 placements, 1,000 scene bootstraps.
- GazeFollow AUC / min L2: `data/gf_eval_*.log`.
