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

import re
def log(f):
    t = open(os.path.join(D, f)).read(); e = int(re.search(r'Best Min L2 of [\d.]+ obtained at epoch (\d+)', t).group(1))
    a, m = re.search(rf'EVAL EPOCH {e}: AUC=([\d.]+), Min L2=([\d.]+)', t).groups(); return f'{float(a):.3f} / {float(m):.3f}'.replace('0.', '.') + f' (ep {e})'
B = rd('gf_benchmark.csv').drop_duplicates('model', keep='last').set_index('model')
P = pd.concat([rd('table1_userVLM_point.csv'), rd('table1_retrain_point.csv')]).drop_duplicates('model').set_index('model')
H = pd.concat([rd('table1_userVLM_heatmap.csv'), rd('table1_retrain_heatmap.csv')]).drop_duplicates('model').set_index('model')
F3 = rd('finding3_round2.csv'); F4 = rd('finding4_before_after.csv').set_index('model')
R = rd('regression.csv')   # the Table S8 regression as reported in the paper (see the tabS08 README)
cols = [('Released', 'Gaze-LLE', 'Gaze-LLE', 'GazeLLE (baseline)', None), ('full 1', 'Gaze-LLE full (seed 1)', 'Gaze-LLE full (seed 1)', 'GazeLLE full (seed 1)', 'log_full.txt'),
        ('full 2', 'Gaze-LLE full (seed 2)', 'Gaze-LLE full (seed 2)', 'GazeLLE full (seed 2)', 'log_full_seed1.txt'),
        ('random 1', 'Gaze-LLE random (seed 1)', 'Gaze-LLE random (seed 1)', 'GazeLLE random (seed 1)', 'log_randomctrl.txt'),
        ('random 2', 'Gaze-LLE random (seed 2)', 'Gaze-LLE random (seed 2)', 'GazeLLE random (seed 2)', 'log_randomctrl_seed1.txt'),
        ('no-hand 1', 'Gaze-LLE no-hand (seed 1)', 'Gaze-LLE (no-hand retrain)', 'GazeLLE (nohand)', 'log_nohand.txt'),
        ('no-hand 2', 'Gaze-LLE no-hand (seed 2)', 'Gaze-LLE no-hand (seed 2)', 'GazeLLE nohand (seed 2)', 'log_nohand_seed1.txt')]
ba = lambda b, a: f'{pc(b)}→{pc(a)}'
f3 = lambda m, s: (lambda r: ba(r.before, r.after))(F3[(F3.model == m) & (F3.set == s)].iloc[0])
g = lambda m: R[(R.model == m) & (R.term == 'is_hand')].iloc[0]
rows = [['GazeFollow AUC / min L2'] + [f"{B.loc['gazelle_baseline', 'auc']:.3f} / {B.loc['gazelle_baseline', 'minl2_corner']:.3f}".replace('0.', '.') if lg is None else log(lg) for _, _, _, _, lg in cols],
        ['GWI on hand, point (heatmap)'] + [f"{pc(P.loc[p, 'all'])} ({pc(H.loc[p, 'all'])})" for _, p, _, _, _ in cols],
        ['Erasure, point (re-pasted → erased)'] + [ba(P.loc[p, 'repaste'], P.loc[p, 'erased']) for _, p, _, _, _ in cols],
        ['Erasure, heatmap'] + [ba(H.loc[p, 'repaste'], H.loc[p, 'erased']) for _, p, _, _, _ in cols],
        [f"Moved away, held ({F3[F3.set == 'far_held'].n.iloc[0]})"] + [f3(f, 'far_held') for _, _, f, _, _ in cols], [f"Moved away, empty ({F3[F3.set == 'far_empty'].n.iloc[0]})"] + [f3(f, 'far_empty') for _, _, f, _, _ in cols],
        ['Hand, 156 placements'] + [ba(F4.loc[f, 'hand_before'], F4.loc[f, 'hand_after']) for _, _, f, _, _ in cols],
        ['Scrambled apple, same placements'] + [ba(F4.loc[f, 'scrambled apple_before'], F4.loc[f, 'scrambled apple_after']) for _, _, f, _, _ in cols],
        ['Hand − scrambled apple (pp, 95% CI)'] + [ci(*g(v)[['coef', 'lo', 'hi']]) for _, _, _, v, _ in cols]]
md(rows, ['Measure'] + [c[0] for c in cols])
print('\nRetrain GazeFollow: best epoch by min L2 in each training log (stock Gaze-LLE eval). Released: official eval (gf_benchmark.csv, corner read-out).')
