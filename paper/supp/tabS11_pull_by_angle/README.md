# Table S11. Pull of each item by its angle from the line of sight

LaTeX: `table.tex` (`\label{tab:supp-objangle}`).

## Where the numbers come from

- `code/make_gain_by_angle.py` computes the table from `objects/per_position.csv` (written by `analyze_objects_v6.py`): placements in rounds 1-2 and the horizontal gradient where the hand and every item stay off target and head; angle between head->hand and head->target; gain in the point measure averaged over the 8 released gaze models. It reproduces every cell, including the "All" row.
- `gain_by_angle.csv` is the bins-only file computed inline at the time (identical bins).

## Files


To regenerate the source CSVs, run the analysis script from the repository root (`.`), with the default `python` (`analysis` environment, `environments/conda_analysis.yml`).
Then run `python code/make_table.py` in this folder.
