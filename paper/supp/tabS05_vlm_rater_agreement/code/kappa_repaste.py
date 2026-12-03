"""Cohen's kappa per VLM for the RE-PASTED answers: user's blind ratings (REPASTE_BLIND_RATING_SHEET_rated.csv) vs Claude's
(results_v5/vlm_erasure/ratings_claude_*.csv, cond repaste). Same method as kappa.py. Run from the repository root.
Also writes repaste_user_flags.csv (model, image, user rating) for the Table 1 re-pasted VLM column."""
import pandas as pd, numpy as np
D = 'results_v6/vlm_rating'
r = pd.read_csv(f'{D}/REPASTE_BLIND_RATING_SHEET_rated.csv'); k = pd.read_csv(f'{D}/REPASTE_KEY_do_not_open_before_rating.csv')
col = [c for c in r.columns if c.startswith('on_hand')][0]; r = r.merge(k[['item', 'model', 'cond', 'image']], on='item')
assert len(r) == 104 and r[col].notna().all() and set(r[col].astype(int)) <= {0, 1}, 'unrated or non-0/1 cells'
cl = pd.concat([pd.read_csv('results_v5/vlm_erasure/ratings_claude_qwen_sentence.csv').assign(model='qwen'),
                pd.read_csv('results_v5/vlm_erasure/ratings_claude_internvl.csv').query("style == 'sentence'").assign(model='internvl')])
m = r.merge(cl[cl.cond == 'repaste'][['model', 'cond', 'image', 'hand']], on=['model', 'cond', 'image'])
assert len(m) == 104, len(m)
def kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int); po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe), po
for g, d in [('qwen', m[m.model == 'qwen']), ('internvl', m[m.model == 'internvl']), ('both', m)]:
    kp, po = kappa(d[col], d.hand); print(f'{g:9s} n={len(d)}  kappa={kp:.3f}  agreement={po:.3f}  user on-hand={d[col].mean():.3f}  Claude={d.hand.mean():.3f}')
dis = m[m[col].astype(int) != m.hand]; dis[['item', 'model', 'cond', 'image', 'response', col, 'hand', 'note']].to_csv(f'{D}/disagreements_repaste.csv', index=False)
m[['model', 'image', col]].rename(columns={col: 'user_on_hand'}).to_csv(f'{D}/repaste_user_flags.csv', index=False)
print(f'{len(dis)} disagreements -> {D}/disagreements_repaste.csv; user flags -> {D}/repaste_user_flags.csv')
