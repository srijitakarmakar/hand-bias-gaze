# VLM answer ratings (Table S5)

The free-text answers of the two VLMs (Qwen3-VL-8B, InternVL3-8B) on the original, re-pasted and hand-erased GWI images were
rated blind by the first author: 1 = the answer names the hand or the held object (including a misnamed object in the hand;
ambiguous answers count as 1), else 0. Model and condition were hidden during rating; items were shuffled.

- `BLIND_RATING_SHEET_rated.csv` (208 answers: original + erased) and `REPASTE_BLIND_RATING_SHEET_rated.csv` (104: re-pasted): the ratings.
- `KEY_do_not_open_before_rating.csv`, `REPASTE_KEY_do_not_open_before_rating.csv`: map items to model and condition.
- `ratings_claude_*.csv`: the second rater's ratings of the same answers, with the same rule.
- `kappa_by_condition.csv`: Cohen's kappa per VLM and condition (`code/kappa.py`, `code/kappa_repaste.py`); `disagreements*.csv`: the items the raters disagree on.
- `repaste_user_flags.csv`: the re-pasted ratings per model and image, used for the re-pasted VLM column of Table 1.
