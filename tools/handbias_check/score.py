"""Step 4: score hand bias (environment: environments/conda_analysis.yml).

Hand region = union of the detected hand boxes, each padded by 0.02 (normalized).
Measures per model and image version (original / re-pasted / erased):
  point on hand : the predicted point lies inside the hand region
  heatmap share : share of the heatmap inside the hand region (heatmap shifted to minimum 0 and normalized to sum 1;
                  the region is mapped to the heatmap grid by floor / ceil)
  min L2        : (only with --gaze) distance from the point to the nearest annotated gaze point, normalized coordinates
  chance        : the hand region's share of the image grid (what a uniform heatmap would score)
Tests, re-pasted vs. erased (main; the hand is the only difference) and original vs. erased:
  ALL    : every usable person; photo-level means (each distinct photo counts once), Wilcoxon signed-rank
  SINGLE : photos with one annotated person; per image, exact McNemar (point) and Wilcoxon (heatmap share, min L2)
  Benjamini-Hochberg correction across the models scored together, within each set x measure x comparison.

Usage: python score.py --edits EDITS --model NAME=RUN_DIR [--model NAME=RUN_DIR ...] [--gaze gaze.csv] --out OUT
RUN_DIR is an output folder of run_model.py. Writes OUT/per_item.csv, OUT/summary.csv and OUT/SUMMARY.md.
"""
import argparse, json, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest, false_discovery_control

ap = argparse.ArgumentParser()
ap.add_argument('--edits', required=True); ap.add_argument('--model', action='append', required=True)
ap.add_argument('--gaze'); ap.add_argument('--out', required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

M = pd.read_csv(f'{a.edits}/manifest.csv'); M = M[M.usable].set_index('item')
BX = {k: [tuple(b) for b in json.loads(s)] for k, s in M.hand_boxes_norm.items()}
GZ = None
if a.gaze:
    g = pd.read_csv(a.gaze); GZ = {}
    for k, r in M.iterrows():
        q = g[(g.image == r.image) & (g.person == r.person)]
        GZ[k] = (q.x.values / r.W, q.y.values / r.H)

def on_hand(x, y, k): return any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in BX[k])
def region(k, h, w):
    m = np.zeros((h, w), bool)
    for b in BX[k]: m[int(np.floor(b[1] * h)):int(np.ceil(b[3] * h)), int(np.floor(b[0] * w)):int(np.ceil(b[2] * w))] = True
    return m
def share(hm, k):
    hm = np.asarray(hm, np.float64); hm = hm - hm.min(); s = hm.sum(); hm = hm / s if s > 0 else hm
    return float(hm[region(k, *hm.shape)].sum())

rows, names = [], []
for spec in a.model:
    name, d = spec.split('=', 1); names.append(name)
    P = pd.read_csv(f'{d}/predictions.csv'); Z = np.load(f'{d}/heatmaps.npz') if os.path.exists(f'{d}/heatmaps.npz') else None
    for r in P.itertuples(index=False):
        if r.item not in M.index or not np.isfinite(r.pred_x): continue
        key = f'{r.version}/{r.item}'
        row = dict(model=name, version=r.version, item=r.item, photo=M.loc[r.item, 'photo'], single=M.loc[r.item, 'n_persons_photo'] == 1,
                   on_hand=on_hand(r.pred_x, r.pred_y, r.item),
                   share=share(Z[key], r.item) if Z is not None and key in Z.files else np.nan,
                   chance=float(region(r.item, 64, 64).mean()))
        if GZ is not None:
            gx, gy = GZ[r.item]; row['min_l2'] = float(np.min(np.hypot(r.pred_x - gx, r.pred_y - gy))) if len(gx) else np.nan
        rows.append(row)
D = pd.DataFrame(rows); D.to_csv(f'{a.out}/per_item.csv', index=False)
MEAS = ['on_hand', 'share'] + (['min_l2'] if GZ is not None else [])

def mcnemar(x, y):
    l, g = int((x & ~y).sum()), int((~x & y).sum()); return binomtest(l, l + g).pvalue if l + g else 1.0
def wil(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return wilcoxon(x, y).pvalue if np.any(np.abs(x - y) > 1e-12) else 1.0

S = []
for setname, sub in (('ALL', D), ('SINGLE', D[D.single])):
    for name in names:
        d = sub[sub.model == name]
        if d.empty: continue
        w = d.pivot_table(index=['photo', 'item'], columns='version', values=MEAS).dropna()
        u = w.groupby(level='photo').mean() if setname == 'ALL' else w
        row = dict(set=setname, model=name, n_items=len(w), n_photos=w.index.get_level_values('photo').nunique(),
                   chance=d.groupby('item').chance.first().mean())
        for m in MEAS:
            for v in ('original', 'repaste', 'erased'): row[f'{m}_{v}'] = w[(m, v)].mean()
        for comp, base in (('rep', 'repaste'), ('orig', 'original')):
            b, e = w[('on_hand', base)].astype(bool), w[('on_hand', 'erased')].astype(bool)
            row[f'lost_{comp}'], row[f'gained_{comp}'] = int((b & ~e).sum()), int((~b & e).sum())
            row[f'p_point_{comp}'] = mcnemar(b.values, e.values) if setname == 'SINGLE' else wil(u[('on_hand', base)], u[('on_hand', 'erased')])
            row[f'p_share_{comp}'] = wil(u[('share', base)], u[('share', 'erased')]) if u[('share', base)].notna().all() else np.nan
            if 'min_l2' in MEAS: row[f'p_minl2_{comp}'] = wil(u[('min_l2', base)], u[('min_l2', 'erased')])
        S.append(row)
S = pd.DataFrame(S)
for col in [c for c in S.columns if c.startswith('p_')]:
    q = np.full(len(S), np.nan)
    for _, idx in S.groupby('set').groups.items():
        ok = [i for i in idx if np.isfinite(S.loc[i, col])]
        if ok: q[ok] = false_discovery_control(S.loc[ok, col].values, method='bh')
    S['q' + col[1:]] = q
S.to_csv(f'{a.out}/summary.csv', index=False)

pf = lambda p: '–' if not np.isfinite(p) else ('<0.001' if p < .001 else f'{p:.3f}')
L = ['# Hand bias: erasing the hands', '', 'Point on hand and heatmap share in % of items; tests re-pasted vs. erased; q = Benjamini-Hochberg across models.', '']
for setname, s in S.groupby('set', sort=False):
    L += [f'## {setname} ({int(s.n_items.max())} items, {int(s.n_photos.max())} photos)', '',
          '| Model | Point on hand: orig. / re-pasted / erased | lost / gained | q | Heatmap share: re-pasted → erased | q | Chance |',
          '|---|---|---|---|---|---|---|']
    for r in s.itertuples():
        L.append(f'| {r.model} | {100 * r.on_hand_original:.1f} / {100 * r.on_hand_repaste:.1f} / {100 * r.on_hand_erased:.1f} | {r.lost_rep} / {r.gained_rep} '
                 f'| {pf(r.q_point_rep)} | {100 * r.share_repaste:.1f} → {100 * r.share_erased:.1f} | {pf(r.q_share_rep)} | {100 * r.chance:.1f} |')
    L.append('')
open(f'{a.out}/SUMMARY.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
