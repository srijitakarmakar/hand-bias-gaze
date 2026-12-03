"""Re-derives the Fig. S6 placement.
Rule (caption): among the placements within 20 deg of the line of sight at which no item touches the target or head, take the one
whose 35 pulls (5 models x 7 items) are closest to their averages (root-mean-square difference).
Input: results_v6/analysis/objects/example_candidates_pull.csv (model, item, image, dx, pull in pp)."""
import sys, numpy as np, pandas as pd
f = sys.argv[1] if len(sys.argv) > 1 else 'data/results_v6/analysis/objects/example_candidates_pull.csv'
c = pd.read_csv(f)
w = c.pivot_table(index=['image', 'dx'], columns=['model', 'item'], values='pull')
w = w.dropna()                                    # placements with all 35 pulls
rms = np.sqrt(((w - w.mean()) ** 2).mean(axis=1)).sort_values()
print(f'{len(w)} candidate placements, {w.shape[1]} pulls each')
print(rms.head(5).round(2).to_string())
