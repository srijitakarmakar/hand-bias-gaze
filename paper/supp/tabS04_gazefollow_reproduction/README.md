# Table S4. Reproducing published GazeFollow results

LaTeX: `table.tex` (`\label{tab:supp-repro}`).

## Where the numbers come from

- `gf_benchmark.py <tag>` runs the official Gaze-LLE/Chong metric code on `results_v6/gf_test/{heatmaps,points}_<tag>` and appends a row to `gf_benchmark.csv` (*_ours = the stored point; *_corner = argmax index / 64). The last "vitgaze" row is the final run (518 px + DARK).
- GazeAnywhere row (2,436 Gaze-Co instances): `code/gazeanywhere_gazeco_subset.py` recomputes it with gf_benchmark.py's own functions: .958 / .102 / .054 (and min L2 .062 on all 3,143 prompted instances, as in Fig. 3).
- The "Published" columns are transcribed from each model's paper. Raw inputs (`results_v6/gf_test/*.npz`, 2.2 GB) are not copied.

## Files


To regenerate the source CSVs, run the analysis script from the repository root (`.`), with the default `python` (`analysis` environment, `environments/conda_analysis.yml`).
Then run `python code/make_table.py` in this folder.
