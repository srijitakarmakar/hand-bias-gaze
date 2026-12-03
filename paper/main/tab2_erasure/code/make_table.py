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

P = rd('table1_userVLM_point.csv').set_index('model'); Hm = rd('table1_userVLM_heatmap.csv').set_index('model'); B = rd('bgpatch.csv').set_index('model')
rows = [[m, pc(P.loc[m, 'all']), pc(P.loc[m, 'repaste']), pc(P.loc[m, 'erased']), pc(B.loc[m, 'point_patched']), qf(P.loc[m, 'q_rep_er']),
         pc(Hm.loc[m, 'repaste']), pc(Hm.loc[m, 'erased']), qf(Hm.loc[m, 'q_rep_er'])] for m in GM]
for m in ('Qwen3-VL', 'InternVL3'):
    r = P.loc[f'{m} (free text)']; rows.append([m, pc(r['all']), pc(r['repaste']), pc(r['erased']), '–', qf(r['q_rep_er']), '–', '–', '–'])
md(rows, ['Model', 'Orig.', 'Rep.', 'Erased', 'Bg.', 'q (point)', 'Rep. (hm)', 'Erased (hm)', 'q (hm)'])
print('\nBg. = mean over the 152 background-patch placements (point_patched); q = BH-adjusted, re-pasted vs erased.')
