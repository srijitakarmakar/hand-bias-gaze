"""FINAL copy of analyze_gf_erasure.py: cell-centre read-out for all models, ViTGaze 518 px; writes results_v6/analysis/final/gf_erasure/.
GazeFollow-test counterfactual hand erasure: analysis (results_v6/gf_erasure, official-preprocessing runs).
Sets: ALL = 1,196 usable images (774 photos); SINGLE = 384 single-person photos (one image per photo).
Hand region = union of the MediaPipe hand boxes padded by 0.02 (normalized), i.e. the boxes of the selection rule.
Measures per model and version (original / re-pasted / erased):
  point on hand  : predicted point (argmax) inside the hand region
  heatmap share  : share of the heatmap (shifted to min 0, normalized) inside the hand region (box mapped to the grid, floor/ceil)
  min L2 / avg L2: argmax point vs the annotator points (normalized coords; GazeFollow convention)
Tests, re-pasted vs erased (main) and original vs erased:
  SINGLE: exact McNemar (points); Wilcoxon signed-rank (heatmap share, min L2), over images.
  ALL   : the same tests on photo-level means (each photo's annotated persons averaged), so photos count once.
BH FDR across models within each set x measure x comparison. GazeAnywhere also on the official-prompt subset.
Writes results_v6/analysis/gf_erasure/{per_image.csv, summary.csv, SUMMARY.md}."""
import os, json, glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest, false_discovery_control
ROOT = '.'; R = f'{ROOT}/results_v6/gf_erasure'; OUT = f'{ROOT}/results_v6/analysis/final/gf_erasure'; os.makedirs(OUT, exist_ok=True)
NAMES = {'gazelle_baseline': 'GazeLLE (baseline)', 'gazelle_full': 'GazeLLE (full)', 'gazelle_randomctrl': 'GazeLLE (randomctrl)', 'gazelle_nohand': 'GazeLLE (nohand)',
         'gazelle_full_seed1': 'GazeLLE (full, seed 1)', 'gazelle_nohand_seed1': 'GazeLLE (nohand, seed 1)',
         'vitgaze': 'ViTGaze', 'chong': 'Chong CNN', 'sharingan': 'Sharingan', 'gazeanywhere': 'GazeAnywhere',
         'page_vits': 'PAGE ViT-S', 'page_vitb': 'PAGE ViT-B', 'page_vithplus': 'PAGE ViT-H+'}
tags = [t for t in NAMES if os.path.exists(f'{R}/points_{t}.csv')]
m = pd.read_csv(f'{ROOT}/gf_erasure/masks_headcheck.csv'); m = m[(m.status == 'ok') & ~m.head_overlap].set_index('path')
LM = json.load(open(f'{ROOT}/gf_erasure/landmarks.json')); ann = {d['path']: d for d in json.load(open(f'{ROOT}/splits/full/test_preprocessed.json'))}
def boxes(p):   # normalized, padded 0.02, clipped
    W, H = LM[p]['W'], LM[p]['H']; out = []
    for h in LM[p]['hands']:
        L = np.array(h['landmarks_px']); x0, y0 = L.min(0); x1, y1 = L.max(0)
        out.append((max(0, x0 / W - .02), max(0, y0 / H - .02), min(1, x1 / W + .02), min(1, y1 / H + .02)))
    return out
BX = {p: boxes(p) for p in m.index}
def on_hand(x, y, p): return any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in BX[p])
def share(hm, p):
    hm = np.asarray(hm, np.float64); hm = hm - hm.min(); s = hm.sum(); hm = hm / s if s > 0 else hm; h, w = hm.shape; msk = np.zeros((h, w), bool)
    for b in BX[p]: msk[int(np.floor(b[1] * h)):int(np.ceil(b[3] * h)), int(np.floor(b[0] * w)):int(np.ceil(b[2] * w))] = True
    return float(hm[msk].sum())
def l2(x, y, p):
    h = ann[p]['heads'][0]; gx, gy = np.array(h['gazex_norm']), np.array(h['gazey_norm'])
    return float(np.min(np.hypot(x - gx, y - gy))), float(np.hypot(x - gx.mean(), y - gy.mean()))

rows = []
for t in tags:
    pt = pd.read_csv(f'{R}/points_{t}.csv'); hz = np.load(f'{R}/heatmaps_{t}.npz') if os.path.exists(f'{R}/heatmaps_{t}.npz') else None
    # FINAL: cell-centre read-out for every model (main-paper rule). Gaze-LLE/PAGE/Chong points are already (i+.5)/64;
    # Sharingan (i+1)/64 -> -0.5/64; ViTGaze (518 px run) and GazeAnywhere (stored 64x64 map) -> argmax cell centre of the stored heatmap.
    if t == 'sharingan': pt[['pred_x', 'pred_y']] = pt[['pred_x', 'pred_y']] - 0.5 / 64
    elif t in ('vitgaze', 'gazeanywhere'):
        def cc(r):
            k = f'{r.cond}/{r.image}'
            if not np.isfinite(r.pred_x) or k not in hz.files: return r.pred_x, r.pred_y
            h = np.asarray(hz[k], np.float32); i, j = divmod(int(h.argmax()), h.shape[1]); return (j + .5) / h.shape[1], (i + .5) / h.shape[0]
        pt[['pred_x', 'pred_y']] = [cc(r) for r in pt.itertuples(index=False)]
    for r in pt.itertuples(index=False):
        if r.image not in m.index or not np.isfinite(r.pred_x): continue
        mn, av = l2(r.pred_x, r.pred_y, r.image)
        rows.append(dict(model=t, cond=r.cond, path=r.image, photo=m.loc[r.image, 'photo_md5'], single=m.loc[r.image, 'n_persons_in_testset'] == 1,
                         prompt_source=getattr(r, 'prompt_source', ''), on_hand=on_hand(r.pred_x, r.pred_y, r.image),
                         share=share(hz[f'{r.cond}/{r.image}'], r.image) if hz is not None else np.nan, min_l2=mn, avg_l2=av))
D = pd.DataFrame(rows); D.to_csv(f'{OUT}/per_image.csv', index=False)

def mcnemar(a, b):
    l, g = int((a & ~b).sum()), int((~a & b).sum()); return (binomtest(l, l + g).pvalue if l + g else 1.0), l, g
def wil(a, b): return wilcoxon(a, b).pvalue if np.any(np.abs(np.asarray(a) - np.asarray(b)) > 1e-12) else 1.0
S = []
for setname, sub in (('ALL (1,196 images / 774 photos)', D), ('SINGLE (384 single-person photos)', D[D.single])):
    for t in tags:
        variants = [('', sub[sub.model == t])]
        if t == 'gazeanywhere': variants.append((' [official prompts only]', sub[(sub.model == t) & (sub.prompt_source == 'gazeco')]))
        for suffix, d in variants:
            w = d.pivot_table(index=['photo', 'path'], columns='cond', values=['on_hand', 'share', 'min_l2', 'avg_l2'])
            w = w.dropna()
            if setname.startswith('ALL'): u = w.groupby(level='photo').mean()
            else: u = w
            row = dict(set=setname, model=NAMES[t] + suffix, n_images=len(w), n_photos=w.index.get_level_values('photo').nunique())
            for meas in ('on_hand', 'share', 'min_l2', 'avg_l2'):
                for c in ('original', 'repaste', 'erased'): row[f'{meas}_{c}'] = w[(meas, c)].mean()
            for comp, base in (('rep', 'repaste'), ('orig', 'original')):
                if setname.startswith('SINGLE'):
                    row[f'p_point_{comp}'], row[f'lost_{comp}'], row[f'gained_{comp}'] = mcnemar(w[('on_hand', base)].astype(bool).values, w[('on_hand', 'erased')].astype(bool).values)
                else:
                    row[f'p_point_{comp}'] = wil(u[('on_hand', base)], u[('on_hand', 'erased')])
                    row[f'lost_{comp}'] = int((w[('on_hand', base)].astype(bool) & ~w[('on_hand', 'erased')].astype(bool)).sum()); row[f'gained_{comp}'] = int((~w[('on_hand', base)].astype(bool) & w[('on_hand', 'erased')].astype(bool)).sum())
                row[f'p_share_{comp}'] = wil(u[('share', base)], u[('share', 'erased')]) if u[('share', base)].notna().all() else np.nan
                row[f'p_minl2_{comp}'] = wil(u[('min_l2', base)], u[('min_l2', 'erased')])
            S.append(row)
S = pd.DataFrame(S)
for col in [c for c in S.columns if c.startswith('p_')]:
    q = np.full(len(S), np.nan)
    for setname, idx in S.groupby('set').groups.items():
        main = [i for i in idx if '[official' not in S.loc[i, 'model'] and np.isfinite(S.loc[i, col])]
        if main: q[main] = false_discovery_control(S.loc[main, col].values, method='bh')
    S['q' + col[1:]] = q
S.to_csv(f'{OUT}/summary.csv', index=False)
pf = lambda p: '–' if not np.isfinite(p) else ('< 0.001' if p < .001 else f'{p:.3f}'); st = lambda q: '*' if np.isfinite(q) and q < .05 else ''
L = ['# GazeFollow-test counterfactual hand erasure (official preprocessing)', '',
     'Hand region = union of padded MediaPipe hand boxes. Tests re-pasted vs erased; ALL: photo-level Wilcoxon; SINGLE: McNemar (points) / Wilcoxon. * = q < 0.05 (BH across models).', '']
for setname, s in S.groupby('set', sort=False):
    L += [f'## {setname}', '', '| Model | n | Point on hand: orig / re-pasted / erased | p (q) | lost/gained | Heatmap share: re-pasted → erased | p (q) | min L2: re-pasted → erased | p (q) |', '|---|---|---|---|---|---|---|---|---|']
    for r in s.itertuples():
        L.append(f'| {r.model} | {r.n_images} | {100 * r.on_hand_original:.1f} / {100 * r.on_hand_repaste:.1f} / {100 * r.on_hand_erased:.1f}% | {pf(r.p_point_rep)} ({pf(r.q_point_rep)}){st(r.q_point_rep)} | {r.lost_rep}/{r.gained_rep} '
                 f'| {100 * r.share_repaste:.1f} → {100 * r.share_erased:.1f}% | {pf(r.p_share_rep)} ({pf(r.q_share_rep)}){st(r.q_share_rep)} | {r.min_l2_repaste:.4f} → {r.min_l2_erased:.4f} | {pf(r.p_minl2_rep)} ({pf(r.q_minl2_rep)}){st(r.q_minl2_rep)} |')
    L.append('')
open(f'{OUT}/SUMMARY.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
