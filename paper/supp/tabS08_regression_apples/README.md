# Table S8. Regression coefficients (hand vs apples at equal salience)

LaTeX: `table.tex` (`\label{tab:supp-reg}`).

## Where the numbers come from

- `analyze_variants_v6.py` -> per model, gain ~ z(saliency) + z(colour contrast) + [hand] + [recognisable apple], reference = scrambled apple; 3,926 de-duplicated placements; 95% CIs from 1,000 scene bootstraps. Terms: is_hand, is_apple, z_sal, z_dE (fractions; x100 = percentage points).
- `data/regression.csv` is the regression as reported in the paper. The paper was written from the run made before the random-removal seed-2 model was trained: `code/analyze_variants_v6_without_random_seed2.py` (the script with that one model removed from its list) reproduces it exactly. The random run-2 rows come from the script as it is now (`code/analyze_variants_v6.py`).
- Why two runs: the script draws every bootstrap from one random stream, so adding a model to its list shifts the later intervals by about 1 point; the coefficients do not change. Re-running `analyze_variants_v6.py` as it is now therefore gives slightly different intervals than the paper.
- Model names in the CSV: "GazeLLE (baseline)" = Gaze-LLE, "Chong CNN" = Chong, "GazeLLE (nohand)" = no-hand run 1.

## Files


## ViTGaze retrain rows

The three `ViTGaze full / random / no-hand (run 1 / 2)` rows come from a separate run of the same regression with the seven ViTGaze models only:
`supp/tabS17_vitgaze_retrain/code/analyze_variants_v6_vitgaze.py` -> `supp/tabS17_vitgaze_retrain/data/variants_vitgaze/regression.csv`.
Because the bootstraps share one random stream, that run's released-ViTGaze interval is [10, 26] instead of the paper's [10, 27]; the coefficients are identical.
