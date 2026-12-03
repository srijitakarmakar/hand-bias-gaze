# Table S16. Gaze-LLE released and retrained on each training set

LaTeX: `table.tex` (`\label{tab:supp-retrain}`).

## Where the numbers come from

- Assembled from: training logs `log_*.txt` (GazeFollow AUC / min L2 of the best epoch, stock Gaze-LLE eval; run 1 = no suffix, run 2 = `_seed1`), `table1_retrain_*.csv` + Table 1 CSVs (GWI, erasure), `finding3_round2.csv` (moved away), `finding4_before_after.csv` (156 placements), `regression.csv` (hand term; the Table S8 regression as reported in the paper, see the tabS08 README).
- Training: stock `gazelle_repo/scripts/train_gazefollow.py`, only data path and seed changed; training lists in `splits/{full,nohand,randomctrl}/`; checkpoints in `checkpoints/`.
- Released Gaze-LLE GazeFollow numbers: `gf_benchmark.csv` (official corner read-out).

## Files

