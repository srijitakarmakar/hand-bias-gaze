# Table 2. Erasing the hand, against two controls

LaTeX: `table.tex` (from the paper's LaTeX source, `sec/4_results.tex`, `\label{tab:erasure}`).

## Where the numbers come from

- Point columns: `table1_userVLM_point.csv` (all = Orig., repaste, erased, q_rep_er = BH-adjusted exact McNemar, re-pasted vs erased, family = 8 gaze models + 2 VLMs).
- Heatmap columns: `table1_userVLM_heatmap.csv` (repaste, erased, q_rep_er = BH-adjusted Wilcoxon, family = 8 gaze models).
- Bg.: `bgpatch.csv`, point_patched = mean over the 152 background-patch placements (`reanalysis_v6.py bgpatch`; images from `make_bgpatch_ctrl.py`).

## Files

