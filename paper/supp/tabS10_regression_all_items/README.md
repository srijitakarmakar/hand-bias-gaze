# Table S10. Regression over all items

LaTeX: `table.tex` (`\label{tab:supp-objreg}`).

## Where the numbers come from

- `analyze_objects_v6.py` -> `objects/regression.csv` (14,024 placements). Terms: is_hand, is_apple, is_mug, is_phone, is_plant, hand_minus_held, held_minus_plant; reference = scrambled items + noise patch.
- `per_position.csv` (59 MB, the regression input) is stored gzipped.

## Files

