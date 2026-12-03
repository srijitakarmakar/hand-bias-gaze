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

from decimal import Decimal, ROUND_HALF_UP
def hu(x, nd):   # round half up (the paper's convention)
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))
def two_step(x, nd):   # single rounding, half up, as in the final paper (the draft rounded twice: 0.02946 -> 0.0295 -> 0.030)
    return hu(x, nd)
def f3(x): return f'{two_step(x, 3):.3f}'.lstrip('0')

K = rd('kappa_by_condition.csv'); rows = []
for c, lab in (('original', 'Original'), ('repaste', 'Re-pasted'), ('erased', 'Erased'), ('all', 'All (312)')):
    g = K[K.condition == c].set_index('model'); k = lambda m: f"{hu(g.loc[m, 'kappa'], 2):.2f}"
    rows.append([lab, k('qwen'), k('internvl'), f"{k('both')} ({g.loc['both', 'agreement']})"])
md(rows, ['Condition', 'Qwen3-VL', 'InternVL3', 'Both'])
