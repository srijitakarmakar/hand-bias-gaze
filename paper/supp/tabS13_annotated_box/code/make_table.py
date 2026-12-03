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

A = rd('supp_table1_annotated_box.csv').set_index('model')
def q13(q): return '<.001' if round(q, 3) == 0 else (f'{q:.3f}' if q < .01 else f'{q:.2f}').replace('0.', '.', 1)   # as printed in Table S13
rows = [[m, pc(A.loc[m, 'all']), pc(A.loc[m, 'held']), pc(A.loc[m, 'empty']), pc(A.loc[m, 'repaste']), pc(A.loc[m, 'erased']), q13(A.loc[m, 'q'])] for m in GM]
rows.sort(key=lambda r: -int(r[1])); md(rows, ['Model', 'all', 'held', 'empty', 'Rep.', 'Erased', 'q'])
