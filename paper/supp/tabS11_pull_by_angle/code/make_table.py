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

import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_gain_by_angle import gain_by_angle, IT   # exact recomputation from data/per_position.csv.gz, incl. the 'All' row
t = gain_by_angle()
rows = [[i] + [f'{round(v):.0f}'.replace('-0', '0') for v in r[IT]] + [int(r.n)] for i, r in t.iterrows()]
md(rows, ['Angle', 'Hand', 'Apple', 'Scr. apple', 'Mug', 'Phone', 'Plant', 'Noise', 'n'])
