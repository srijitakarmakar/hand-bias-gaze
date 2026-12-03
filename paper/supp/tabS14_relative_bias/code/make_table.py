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

P = pd.concat([rd('table1_userVLM_point.csv'), rd('table1_retrain_point.csv')]).drop_duplicates('model').set_index('model')
H = pd.concat([rd('table1_userVLM_heatmap.csv'), rd('table1_retrain_heatmap.csv')]).drop_duplicates('model').set_index('model')
Rb = rd('relative_bias.csv').set_index('model')
ret = [('Gaze-LLE full, run 1', 'Gaze-LLE full (seed 1)', 'Gaze-LLE full (seed 1)'), ('Gaze-LLE full, run 2', 'Gaze-LLE full (seed 2)', 'Gaze-LLE full (seed 2)'),
       ('Gaze-LLE random, run 1', 'Gaze-LLE random (seed 1)', 'Gaze-LLE random (seed 1)'), ('Gaze-LLE random, run 2', 'Gaze-LLE random (seed 2)', 'Gaze-LLE random (seed 2)'),
       ('Gaze-LLE no-hand, run 1', 'Gaze-LLE no-hand (seed 1)', 'Gaze-LLE (no-hand retrain)'), ('Gaze-LLE no-hand, run 2', 'Gaze-LLE no-hand (seed 2)', 'Gaze-LLE no-hand (seed 2)')]
rows = []
for lab, kp, kr in [(m, m, m) for m in GM] + ret:
    if kr not in Rb.index: rows.append([lab, '(not in relative_bias.csv)'] + [''] * 6); continue
    r = Rb.loc[kr]; q = r.q_rel_rep_er if lab in GM else r.p_rel_rep_er
    rows.append([lab, pc(P.loc[kp, 'all']), pc(H.loc[kp, 'all']), f'{r.rel_original:+.2f}', pc(r.rel_frac_closer_hand_orig), pc(r.on_target_original),
                 f'{r.rel_repaste:+.2f} → {r.rel_erased:+.2f}', ('.050' if round(q, 2) == .05 else qf(q))])   # the paper prints 0.0501 as .050
md(rows, ['Model', 'point (%)', 'heatmap (%)', 'mean b', 'b>0 (%)', 'on target (%)', 'b: re-pasted → erased', 'q (released) / p (retrains)'])
