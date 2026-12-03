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

# data/regression.csv = the regression as reported in the paper (see README: run without the random seed-2 model + that model's rows).
nm = {'GazeLLE (baseline)': 'Gaze-LLE', 'Chong CNN': 'Chong'}
def r0(x, t): return hu(100 * x, 0)   # single rounding (two-step rounding was a slip; paper corrected)
def cit(t, c, lo, hi): return (f'{r0(c, t):+.0f} [{r0(lo, t):.0f}, {r0(hi, t):.0f}]').replace('-', '\u2212')
R = rd('regression.csv'); R['model'] = R.model.replace(nm)
g = lambda m, t: R[(R.model == m) & (R.term == t)].iloc[0]
rows = [[m] + [cit(t, *g(m, t)[['coef', 'lo', 'hi']]) for t in ('is_hand', 'is_apple', 'z_sal', 'z_dE')] for m in GM]
rows.sort(key=lambda r: -g(r[0], 'is_hand').coef)   # paper order: unrounded hand coefficient
for lab, m in (('full', 'GazeLLE full (seed {})'), ('random', 'GazeLLE random (seed {})'), ('no-hand', ('GazeLLE (nohand)', 'GazeLLE nohand (seed 2)'))):
    ms = m if isinstance(m, tuple) else (m.format(1), m.format(2))
    rows.append([f'Gaze-LLE {lab} (run 1 / 2)'] + [' / '.join(f"{r0(g(x, t).coef, t):+.0f}".replace("-", "\u2212") for x in ms) for t in ('is_hand', 'is_apple', 'z_sal', 'z_dE')])
    rows.append([f'   hand interval (run 1 / 2)', ' / '.join(f"[{r0(g(x, 'is_hand').lo, 'is_hand'):.0f}, {r0(g(x, 'is_hand').hi, 'is_hand'):.0f}]".replace('-', '−') for x in ms), '', '', ''])
md(rows, ['Model', 'Hand', 'Recognizable apple', 'Saliency (SD)', 'Color contrast (SD)'])
print('\nn placements:', int(R.n.iloc[0]))
