# Table S14. Absolute versus relative hand bias

LaTeX: `table.tex` (`\label{tab:supp-relbias}`).

## Where the numbers come from

- `reanalysis_v6.py relbias` -> `relative_bias.csv`: b = (d_t - d_h) / (d_t + d_h) per predicted point; rel_original = mean b, rel_frac_closer_hand_orig = share with b > 0, on_target_original = share in the target box; q_rel_rep_er = BH-adjusted Wilcoxon (released), p_rel_rep_er (retrains, uncorrected).
- Absolute columns: Table 1 CSVs (released) and `table1_retrain_*.csv` (retrains). `relbias` is not in the script's default run.

## Files

