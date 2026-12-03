# Table S3. Models evaluated

LaTeX: `table.tex` (`\label{tab:supp-models}`).

## Where the numbers come from

- Year, architecture, backbone, backbone training and parameter counts: `data/models_transcribed.csv`, transcribed from the paper (counted from the checkpoints at the time; no script saved).
- GF min L2: `gf_benchmark.csv` with each repo's official read-out (corner for Gaze-LLE, Chong, PAGE; own point for ViTGaze 518+DARK and Sharingan). GazeAnywhere .054 is on the 2,436 Gaze-Co instances (tabS04 `gazeanywhere_gazeco_subset.py`).
- GWI hand: Table 1 values (`table1_userVLM_*.csv`).

## Files


To regenerate the source CSVs, run the analysis script from the repository root (`.`), with the default `python` (`analysis` environment, `environments/conda_analysis.yml`).
Then run `python code/make_table.py` in this folder.
