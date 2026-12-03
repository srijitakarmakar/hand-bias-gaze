# Table S1. Human judgments on GWI, by group

LaTeX: `table.tex` (`\label{tab:supp-human}`).

## Where the numbers come from

- `human_pooled_clicks.csv`: one row per click (5,850); study lab / online; condition present = object held, absent = empty hand; hand / target = click in the detected hand box / v2 target box. It and `human_clicks_online_rescored.csv` (online study rescored with the detected hand box and v2 targets) were computed interactively (no script).
- Raw click files: `human_clicks_lab.csv` (lab study, 50 participants, P001-P050) and `human_clicks_online.csv` (online study, 175 participants, P051-P225; its in_* flags use the earlier boxes, so use the rescored file). `human_online_demographics.csv`: age, sex and country of the online participants.
- One online participant started the study twice; only the first session is used (as in the paper).
- `make_table.py` recomputes every cell (exact binomial CIs), rounding as in the paper.

## Files

To regenerate the source CSVs, run the analysis script from the repository root (`.`), with the default `python` (`analysis` environment, `environments/conda_analysis.yml`).
Then run `python code/make_table.py` in this folder.
