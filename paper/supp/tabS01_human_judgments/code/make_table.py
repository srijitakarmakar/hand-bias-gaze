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

from scipy.stats import binomtest
h = rd('human_pooled_clicks.csv'); h['hand'] = h['hand'].astype(str) == 'True'; h['target'] = h['target'].astype(str) == 'True'
def b(x): return f'{hu(x, 2):.2f}' if x < 0.1 else f'{two_step(x, 1):.1f}'   # CI bounds as printed in the paper
rows = []
for name, g in (('Lab', h[h.study == 'lab']), ('Online', h[h.study == 'online']), ('Pooled', h)):
    k, n = int(g.hand.sum()), len(g); c = binomtest(k, n).proportion_ci(method='exact')
    rows.append([name, g.participant.nunique(), f'{n:,}', f'{hu(100 * k / n, 1):.1f} [{b(100 * c.low)}, {b(100 * c.high)}]',
                 f"{hu(100 * g[g.condition == 'present'].hand.mean(), 1):.1f}", f"{hu(100 * g[g.condition == 'absent'].hand.mean(), 1):.1f}".replace('0.0', '0'),
                 f'{hu(100 * g.target.mean(), 1):.1f}'])
md(rows, ['Group', 'n', 'Judgments', 'On a hand: all [95% CI]', 'held', 'empty', 'Target (%)'])
