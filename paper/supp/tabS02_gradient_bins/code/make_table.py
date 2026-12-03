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

p = rd('positions_v2.csv'); p = p[p.dx != 0].copy(); p['excl'] = (p.on_target > 0) | (p.on_head > 0)
p['bin'] = pd.cut(p.head_dist, np.arange(150, 701, 50))
g = p.groupby('bin', observed=True).agg(placements=('excl', 'size'), excluded=('excl', 'sum'))
g['kept'] = g.placements - g.excluded; g['scenes'] = p[~p.excl].groupby('bin', observed=True).scene.nunique()
rows = [[f'{int(i.left)}–{int(i.right)}', r.placements, int(r.excluded), int(r.kept), int(r.scenes)] for i, r in g.iterrows()]
md(rows, ['Distance (px)', 'Placements', 'Excluded', 'Kept', 'Scenes'])
c = rd('supp_gradient_bins.csv').iloc[:len(g)]
assert (c[['placements', 'excluded', 'kept', 'scenes']].values == g[['placements', 'excluded', 'kept', 'scenes']].values).all()
print('\n(recomputed from positions_v2.csv; identical to supp_gradient_bins.csv)')
