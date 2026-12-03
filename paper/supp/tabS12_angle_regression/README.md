# Table S12. What drives the pull of a moved hand

LaTeX: `table.tex` (`\label{tab:supp-angle}`).

## Where the numbers come from

- `reanalysis_v6.py angreg` -> `gradient_angle_regression.csv` (coef_pp per SD; sig = 95% scene-bootstrap interval excludes 0). Not part of the script's default run: call it with `angreg` explicitly.
- Re-running it now adds a "Gaze-LLE random (seed 2)" block (that model was trained after this CSV was written); every row shown in the paper is unchanged.

## Files

