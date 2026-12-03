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

B = rd('gf_benchmark.csv').drop_duplicates('model', keep='last').set_index('model')
rule = {'chong': 'corner', 'vitgaze': 'ours', 'sharingan': 'ours', 'gazelle_baseline': 'corner', 'page_vits': 'corner', 'page_vitb': 'corner', 'page_vithplus': 'corner'}
name = {'chong': 'Chong', 'vitgaze': 'ViTGaze', 'sharingan': 'Sharingan', 'gazelle_baseline': 'Gaze-LLE', 'page_vits': 'PAGE ViT-S', 'page_vitb': 'PAGE ViT-B', 'page_vithplus': 'PAGE ViT-H+'}
pub = {'chong': '.921 / .137 / .077', 'vitgaze': '.949 / .105 / .047', 'sharingan': '.944 / .113 / .057', 'gazelle_baseline': '.956 / .104 / .045',
       'page_vits': '– / .086 / .033', 'page_vitb': '– / .081 / .030', 'page_vithplus': '– / .080 / .029'}   # published values, transcribed from the papers
rows = [[name[t], f3(B.loc[t, 'auc']), f3(B.loc[t, f'avgl2_{rule[t]}']), f3(B.loc[t, f'minl2_{rule[t]}']), pub[t]] for t in rule]
rows.append(['GazeAnywhere† (code/gazeanywhere_gazeco_subset.py)', '.958', '.102', '.054', '.952 / .113 / .062'])
rows.append(['Human (Recasens et al.; published)', '–', '–', '–', '.924 / .096 / .040'])
md(rows, ['Model', 'AUC', 'avg L2', 'min L2', 'Published AUC / avg / min'])
print('\nOfficial read-out of each repository; 4,782 test persons. † 2,436 Gaze-Co instances (values printed by the script named in the row).')
