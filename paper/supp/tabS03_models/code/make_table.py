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

M = rd('models_transcribed.csv'); P = rd('table1_userVLM_point.csv').set_index('model'); Hm = rd('table1_userVLM_heatmap.csv').set_index('model')
B = rd('gf_benchmark.csv').drop_duplicates('model', keep='last').set_index('model')
off = {'Chong et al.': ('chong', 'minl2_corner'), 'ViTGaze': ('vitgaze', 'minl2_ours'), 'Sharingan': ('sharingan', 'minl2_ours'), 'Gaze-LLE': ('gazelle_baseline', 'minl2_corner'),
       'PAGE ViT-S': ('page_vits', 'minl2_corner'), 'PAGE ViT-B': ('page_vitb', 'minl2_corner'), 'PAGE ViT-H+': ('page_vithplus', 'minl2_corner')}
rows = []
for r in M.itertuples():
    k = r.model.replace('Chong et al.', 'Chong').replace('Qwen3-VL-8B', 'Qwen3-VL (free text)').replace('InternVL3-8B', 'InternVL3 (free text)')
    gf = f3(B.loc[off[r.model][0], off[r.model][1]]) if r.model in off else ('.054†' if r.model == 'GazeAnywhere' else '–')
    hm = pc(Hm.loc[k, 'all']) if k in Hm.index else '–'
    rows.append([r.model, r.year, r.architecture, r.backbone, r.backbone_training, r.params_total_trained, gf, f'{pc(P.loc[k, "all"])} / {hm}'])
md(rows, ['Model', 'Year', 'Architecture', 'Backbone', 'Backbone training', 'Params (M)', 'GF min L2', 'GWI hand point / heatmap'])
print('\n† Gaze-Co subset (2,436 instances): see tabS04 code/gazeanywhere_gazeco_subset.py. Year to parameter columns transcribed from the paper.')
