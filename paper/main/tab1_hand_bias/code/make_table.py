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

P = rd('table1_userVLM_point.csv').set_index('model'); Hm = rd('table1_userVLM_heatmap.csv').set_index('model')
rows = [[m, pc(P.loc[m, 'all']), pc(P.loc[m, 'held']), pc(P.loc[m, 'empty']), pc(Hm.loc[m, 'all'])] for m in GM]
rows += [[m, pc(P.loc[f'{m} (free text)', 'all']), pc(P.loc[f'{m} (free text)', 'held']), pc(P.loc[f'{m} (free text)', 'empty']), '–'] for m in ('Qwen3-VL', 'InternVL3')]
h = rd('human_pooled_clicks.csv'); h['hand'] = h['hand'].astype(str) == 'True'
rows.append([f'Humans (n={h.participant.nunique()})', pc(h.hand.mean(), 1), pc(h[h.condition == 'present'].hand.mean(), 1), pc(h[h.condition == 'absent'].hand.mean(), 1), '–'])
s = rd('shifts.csv'); s = s[s.cond == 'original']; ch = ((s.hand_x2 - s.hand_x1) * (s.hand_y2 - s.hand_y1) / (750 * 600)).mean()
rows.append(['Chance', pc(ch, 1), '', '', pc(ch, 1)])
md(rows, ['Model', 'point: all', 'held', 'empty', 'heatmap share (%)'])
print(f'\nhuman judgments: {len(h)} ({h.hand.sum()} on a hand)')
