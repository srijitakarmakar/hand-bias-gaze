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

F = rd('f4_objects.csv'); F = F[F.set == 'common']
items = ['hand', 'apple', 'mug', 'phone', 'plant', 'noise_square']
rows = [[m] + [pc(F[(F.model == m) & (F.item == i)].after.iloc[0]) for i in items] for m in GM + ['Gaze-LLE random (seed 1)', 'Gaze-LLE random (seed 2)', 'Gaze-LLE no-hand (seed 1)', 'Gaze-LLE no-hand (seed 2)']]
md(rows, ['Model', 'Hand', 'Apple', 'Mug', 'Phone', 'Plant', 'Noise']); print('\nplacements:', int(F.n.iloc[0]), '; before the move: %s-%s%%' % (pc(F.before.min()), pc(F.before.max())))
