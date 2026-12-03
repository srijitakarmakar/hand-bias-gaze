"""Rebuilds this table's numbers from ../data (prints markdown). Run: python code/make_table.py"""
import os, numpy as np, pandas as pd
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
def rd(f, **k): return pd.read_csv(os.path.join(D, f), **k)
def pc(x, d=0): return '–' if pd.isna(x) else f'{100 * x:.{d}f}'
def qf(q):
    if pd.isna(q): return '–'
    s = '<.001' if q < .001 else (f'{q:.3f}' if q < .01 else f'{q:.2f}')
    return s.replace('0.', '.', 1)
def ci(c, lo, hi): return f'{100 * c:+.0f} [{100 * lo:.0f}, {100 * hi:.0f}]'.replace('-', '−')
def md(rows, cols): print('| ' + ' | '.join(cols) + ' |'); print('|' + '---|' * len(cols)); [print('| ' + ' | '.join(map(str, r)) + ' |') for r in rows]
GM = ['Gaze-LLE', 'ViTGaze', 'GazeAnywhere', 'Chong', 'Sharingan', 'PAGE ViT-S', 'PAGE ViT-H+', 'PAGE ViT-B']   # Table 1 order

S = rd('summary.csv'); order = [('Released', 'gazelle_baseline'), ('full 1', 'gazelle_full'), ('full 2', 'gazelle_full_seed1'), ('random 1', 'gazelle_randomctrl'),
                                ('random 2', 'gazelle_randomctrl_seed1'), ('no-hand 1', 'gazelle_nohand'), ('no-hand 2', 'gazelle_nohand_seed1')]
f = lambda x: f'{x:.3f}'.lstrip('0')
rows = []
for sub, meas in (('on_hand', ['min_l2', 'avg_l2', 'auc', 'pred_on_hand']), ('near_hand', ['min_l2', 'pred_on_hand']), ('ref_far', ['min_l2', 'pred_on_hand'])):
    d = S[S.subset == sub].set_index('model')
    rows.append([f'**{sub}** ({int(d.n.iloc[0])} instances, {int(d.n_photos.iloc[0])} photos)'] + [''] * len(order))
    for m in meas: rows.append([m] + [(pc(d.loc[t, m], 1 if sub == 'ref_far' else 0) if m == 'pred_on_hand' else f(d.loc[t, m])) for _, t in order])
md(rows, ['Subset / measure'] + [o[0] for o in order])
