# Table S15. Erasing non-target hands in GazeFollow test images

LaTeX: `table.tex` (`\label{tab:supp-gf}`).

## Where the numbers come from

- `analyze_gf_erasure_final.py` -> `final/gf_erasure/summary.csv`; the table uses the "ALL (1,196 images / 774 photos)" rows. Images: `gf_erasure_select.py` (selection), `gf_erasure_masks.py` (SAM masks), `gf_erasure_inpaint.py` (LaMa + re-pasted control); model runs in `results_v6/gf_erasure/`.

## Files

