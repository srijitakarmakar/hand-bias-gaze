"""Rebuild Table S17 (ViTGaze retrains) and the ViTGaze rows of Table S8 from data/.
Run in this folder: python code/make_table.py"""
import re, os, decimal, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')
def r0(x):  # Python rounding (half to even), as used for the same rows in Table S6 (e.g. ViTGaze 4->52 from 52.5, Sharingan 2->36 from 2.5)
    return round(float(100 * x))
def gf(log):  # official ViTGaze eval: |AUC|min dist|avg dist|
    v = [l for l in open(f'data/{log}') if l.startswith('|0.')][0].strip('|\n').split('|'); return float(v[0]), float(v[1])
G = pd.read_csv('data/vitgaze_gwi.csv').set_index('model')
R = pd.read_csv('data/variants_vitgaze/regression.csv'); R = R.pivot(index='model', columns='term', values='coef') * 100
LOG = {'released': 'gf_eval_released.log', 'full run 1': 'gf_eval_full.log', 'full run 2': 'gf_eval_full_run2.log', 'random run 1': 'gf_eval_randomctrl.log',
       'random run 2': 'gf_eval_randomctrl_run2.log', 'no-hand run 1': 'gf_eval_nohand.log', 'no-hand run 2': 'gf_eval_nohand_run2.log'}
RNAME = {'released': 'ViTGaze', 'full run 1': 'ViTGaze full (run 1)', 'full run 2': 'ViTGaze full (run 2)', 'random run 1': 'ViTGaze random (run 1)',
         'random run 2': 'ViTGaze random (run 2)', 'no-hand run 1': 'ViTGaze no-hand (run 1)', 'no-hand run 2': 'ViTGaze no-hand (run 2)'}
def hu(x, d=3):  # half-up to d decimals, no leading 0
    return str(decimal.Decimal(str(float(x))).quantize(decimal.Decimal('1.' + '0' * d), rounding=decimal.ROUND_HALF_UP)).lstrip('0')
rows = {}
for m in LOG:
    g = G.loc[m]; a, l = gf(LOG[m]); rr = R.loc[RNAME[m]]
    rows[m] = [f'{hu(a)} / {hu(l)}', f"{r0(g.point_all)} ({r0(g.heatmap_all)})", f"{r0(g.er_point_rep)}->{r0(g.er_point_erased)}", f"{r0(g.er_hm_rep)}->{r0(g.er_hm_erased)}",
               f"{r0(g.far_held_before)}->{r0(g.far_held_after)}", f"{r0(g.far_empty_before)}->{r0(g.far_empty_after)}",
               f"{r0(g.hand156_before)}->{r0(g.hand156_after)}", f"{r0(g.scr156_before)}->{r0(g.scr156_after)}", f"{rr.is_hand:+.0f}"]
T = pd.DataFrame(rows, index=['GF AUC / min L2', 'GWI on hand, point (heatmap)', 'Erasure, point', 'Erasure, heatmap', 'Moved away, held',
                              'Moved away, empty', 'Hand, 156', 'Scrambled apple, 156', 'Hand - scrambled apple'])
out = ['# Table S17 rebuilt from data/', '', T.to_string(), '', '# p values', '']
for m in LOG:
    g = G.loc[m]; out.append(f"- {m}: erasure point p={g.er_point_p:.3g}, heatmap p={g.er_hm_p:.3g}; moved held p={g.far_held_p:.2g}, empty p={g.far_empty_p:.2g}")
s8 = []
for k in ['full', 'random', 'no-hand']:
    a, b = R.loc[f'ViTGaze {k} (run 1)'], R.loc[f'ViTGaze {k} (run 2)']
    s8.append(f"ViTGaze {k} (run 1 / 2): " + ' | '.join(f'{a[t]:+.0f} / {b[t]:+.0f}' for t in ['is_hand', 'is_apple', 'z_sal', 'z_dE']))
out += ['', '# Table S8, ViTGaze rows (hand, recognizable apple, saliency, color contrast)', ''] + ['- ' + x for x in s8]
print('\n'.join(out))
Rlo = pd.read_csv('data/variants_vitgaze/regression.csv'); Rlo = Rlo[Rlo.term == 'is_hand'].set_index('model')
print('hand-term 95% CIs:', {m: (round(100 * x.lo), round(100 * x.hi)) for m, x in Rlo.iterrows()})
