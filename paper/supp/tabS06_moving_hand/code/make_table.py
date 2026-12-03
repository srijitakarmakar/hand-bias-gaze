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

F = rd('finding3_round2.csv'); G = lambda m, s: F[(F.model == m) & (F.set == s)].iloc[0]
rows = [[m] + [f"{pc(G(m, s).before)} → {pc(G(m, s).after)}" for s in ('far_held', 'far_empty', 'closer')] for m in GM]
rows.sort(key=lambda r: -float(r[1].split('→')[1]))
md(rows, ['Model', f"held ({G('Gaze-LLE', 'far_held').n})", f"empty ({G('Gaze-LLE', 'far_empty').n})", f"closer ({G('Gaze-LLE', 'closer').n})"])
print('\nmax q (released gaze models, moved away):', qf(F[F.model.isin(GM) & F.set.str.startswith('far')].q.max()))
