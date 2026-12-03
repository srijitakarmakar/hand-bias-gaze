# Table 1. Hand bias on the original GWI photographs

LaTeX: `table.tex` (from the paper's LaTeX source, `sec/4_results.tex`, `\label{tab:bias}`).

## Where the numbers come from

- Gaze-model rows: `reanalysis_v6.py table1` -> `table1_userVLM_point.csv` (columns all / held / empty = share of the 52 / 26 / 26 originals with the cell-centre point in the detected hand box) and `table1_userVLM_heatmap.csv` (column all = mean heatmap share in the box).
- VLM rows: same CSV, rows "Qwen3-VL (free text)" / "InternVL3 (free text)" = the author's blind ratings (`results_v6/vlm_rating/BLIND_RATING_SHEET_rated.csv` + `repaste_user_flags.csv`, read by `reanalysis_v6.py` when the rated sheet exists).
- Humans row: `human_pooled_clicks.csv` (lab 1,300 + online 4,550 clicks; `hand` = click inside the detected hand box). The pooled file was computed interactively, without a script (online study rescored with the detected box and v2 targets, duplicate Prolific session dropped).
- Chance: mean area of the detected hand box (`gwi_shift_v4/shifts.csv`, cond == original) / (750 x 600) = 5.9%.
- The CSV also has a "Gaze-LLE (no-hand retrain)" row, not shown in Table 1 (it is in Table S16).

## Files

