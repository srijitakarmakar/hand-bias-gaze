# Table S13. Tables 1 and 2 with the annotated hand-object box

LaTeX: `table.tex` (`\label{tab:supp-annot}`).

## Where the numbers come from

- The Table 1/2 point measure with the annotated hand-object box (`Bounding_boxes_out_v2.csv`, handObj) in place of the detected box.
- `code/make_annotated_box_csv.py` rebuilds `supp_table1_annotated_box.csv` from the model outputs with `reanalysis_v6.py`'s own functions; q = BH over the 8 released gaze models.

## Files


To regenerate the source CSVs, run the analysis script from the repository root (`.`), with the default `python` (`analysis` environment, `environments/conda_analysis.yml`).
Then run `python code/make_table.py` in this folder.
