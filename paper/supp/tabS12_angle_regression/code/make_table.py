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

R = rd('gradient_angle_regression.csv'); g = lambda m, t: R[(R.model == m) & (R.term == t)].iloc[0]
T = [('angle', 'Angle'), ('dE_ring', 'Color contrast'), ('dist', 'Distance'), ('sal_rel', 'Saliency')]
rows = [[m] + [f"{g(m, t).coef_pp:+.1f}{'*' if g(m, t).sig else ''}" for t, _ in T] for m in GM]
rows.sort(key=lambda r: float(r[1].rstrip('*')))
md(rows, ['Model'] + [l for _, l in T]); print('\n* = 95% bootstrap interval excludes zero (bold in the paper)')
