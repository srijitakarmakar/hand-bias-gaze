# Table S2. Horizontal-gradient placements per distance bin

LaTeX: `table.tex` (`\label{tab:supp-bins}`).

## Where the numbers come from

- `supp_gradient_bins.csv` was computed inline (interactive Python session); no script was saved.
- `make_table.py` recomputes it from `gwi_gradient_h/positions_v2.csv` (written by `make_gradient_h.py`; on_target re-flagged with the corrected targets by `recompute_target_overlap_v2.py`): placements with dx != 0, binned by head_dist (hand centre to head centre); excluded = on_target or on_head; scenes = distinct scenes among the kept placements.

## Files


To regenerate the source CSVs, run the analysis script from the repository root (`.`), with the default `python` (`analysis` environment, `environments/conda_analysis.yml`).
Then run `python code/make_table.py` in this folder.
