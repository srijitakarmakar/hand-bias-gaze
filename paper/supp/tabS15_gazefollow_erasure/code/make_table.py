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

S = rd('summary.csv'); S = S[S.set.str.startswith('ALL')].set_index('model')
nm = {'Gaze-LLE': 'GazeLLE (baseline)', 'Chong': 'Chong CNN', 'GazeAnywhere': 'GazeAnywhere'}
star = lambda q: '*' if q < .05 else ''
rows = []
for m in GM:
    r = S.loc[nm.get(m, m)]
    rows.append([m, pc(r.on_hand_original, 1), pc(r.on_hand_repaste, 1), pc(r.on_hand_erased, 1) + star(r.q_point_rep),
                 f'{pc(r.share_repaste, 1)} → {pc(r.share_erased, 1)}{star(r.q_share_rep)}', f'{r.min_l2_repaste:.4f} → {r.min_l2_erased:.4f}{star(r.q_minl2_rep)}'])
md(rows, ['Model', 'Orig.', 'Rep.', 'Erased', 'Heatmap Rep. → Erased', 'min L2 Rep. → Erased'])
print('\n* q < .05 (re-pasted vs erased, photo-level tests, BH across models). Set:', S.index.size, 'models,', int(S.n_images.iloc[0]), 'images /', int(S.n_photos.iloc[0]), 'photos')
