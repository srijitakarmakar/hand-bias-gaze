"""Within-dataset correlations between accuracy and hand bias across models (supplementary).
For each dataset (GWI originals; GazeFollow test) and each released gaze model, four model-level numbers on the same images:
  accuracy, distance : mean distance (normalized image coordinates) from the predicted point to the target
                       GWI: centre of the annotated target box (corrected targets); GazeFollow: the nearest annotator point (= min L2)
  accuracy, hit rate : % of images whose distance is <= 0.15 (also 0.10 as a check)
  bias, absolute     : point: % of images whose predicted point lies in a hand box; heatmap: mean share of the heatmap (shifted to min 0,
                       normalized to sum 1) inside the hand box (GazeFollow: inside the union of the hand boxes)
                       GWI: detected hand + held-object box; GazeFollow: MediaPipe hand boxes padded by 0.02 (normalized), any hand
  bias, relative     : mean over images of (d_target - d_hand) / (d_target + d_hand); d_hand = distance to the nearest hand-box centre,
                       d_target = as for accuracy, distance; +1 = on the hand, -1 = on the target
Points: main-paper rule (centre of the highest-valued heatmap cell) for every model. GazeFollow images: the 4,782 test persons whose image has
>= 1 detected hand and no annotator point inside a padded hand box (a hand is never the answer), restricted to those with a GazeAnywhere
prompt so that all models are scored on the same images. Correlations across the 8 released models (Pearson r, Spearman rho, two-sided p);
the Gaze-LLE retrains (mean of available training runs) are plotted but not included. Writes results_v6/analysis/final/within_dataset/."""
import os, json, numpy as np, pandas as pd, matplotlib
from scipy.stats import pearsonr, spearmanr
matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.chdir('.'); OUT = 'results_v6/analysis/final/within_dataset'; os.makedirs(OUT, exist_ok=True)
W, H = 750, 600; THR = (0.15, 0.10)
PUB = [('gazelle_baseline', 'Gaze-LLE'), ('vitgaze', 'ViTGaze'), ('gazeanywhere', 'GazeAnywhere'), ('chong', 'Chong'), ('sharingan', 'Sharingan'),   # Table 1 order
       ('page_vits', 'PAGE ViT-S'), ('page_vithplus', 'PAGE ViT-H+'), ('page_vitb', 'PAGE ViT-B')]
RET = [('full', ['gazelle_full', 'gazelle_full_seed1']), ('random', ['gazelle_randomctrl', 'gazelle_randomctrl_seed1']), ('no-hand', ['gazelle_nohand', 'gazelle_nohand_seed1'])]
V6 = {'chong', 'vitgaze', 'sharingan', 'gazeanywhere', 'gazelle_full_seed1', 'gazelle_nohand_seed1', 'gazelle_randomctrl_seed1'}
def centre(d, tag, gf):
    """points by the main-paper rule; d = folder. GazeAnywhere on GWI: native-map centre points; elsewhere argmax of the stored map."""
    if tag == 'gazeanywhere' and not gf: return pd.read_csv(f'{d}/points_gazeanywhere_centre.csv')
    p = pd.read_csv(f'{d}/points_{tag}.csv')
    if tag == 'sharingan': p[['pred_x', 'pred_y']] -= 0.5 / 64
    elif tag in ('vitgaze', 'gazeanywhere'):
        z = np.load(f'{d}/heatmaps_{tag}.npz'); xy = []
        for r in p.itertuples():
            k = f'{r.cond}/{r.image}'
            if k not in z.files: xy.append((np.nan, np.nan)); continue
            h = np.asarray(z[k], np.float32); i, j = divmod(int(h.argmax()), h.shape[1]); xy.append(((j + .5) / h.shape[1], (i + .5) / h.shape[0]))
        p[['pred_x', 'pred_y']] = np.array(xy)
    return p

def hm_file(d, tag, gf):
    if tag == 'gazeanywhere' and not gf: return f'{d}/heatmaps_gazeanywhere_native.npz'
    return f'{d}/heatmaps_{tag}.npz'
def share_boxes(hm, boxes):   # boxes in normalized coords; union of boxes on the heatmap grid (same cell rule as reanalysis_v6.share)
    hm = np.asarray(hm, np.float64); hm = hm - hm.min(); t = hm.sum(); hm = hm / t if t > 0 else hm; h, w = hm.shape; m = np.zeros((h, w), bool)
    for x1, y1, x2, y2 in boxes: m[int(np.floor(y1 * h)):int(np.ceil(y2 * h)), int(np.floor(x1 * w)):int(np.ceil(x2 * w))] = True
    return float(hm[m].sum())

# ---------------- GWI (52 originals)
BB = pd.read_csv('annotations/Bounding_boxes_out_v2.csv').set_index('ImageFile')
SH = pd.read_csv('gwi_shift_v4/shifts.csv'); HB = SH[SH.cond == 'original'].set_index('image')[['hand_x1', 'hand_y1', 'hand_x2', 'hand_y2']]; IM = sorted(HB.index)
def gwi(tag):
    p = centre(f"{'results_v6' if tag in V6 else 'results_v5'}/erasure_hm", tag, False); p = p[p.cond == 'original'].set_index('image').loc[IM]
    x, y = p.pred_x.values, p.pred_y.values; hb = HB.loc[IM].values / [W, H, W, H]
    b = BB.loc[IM]; tc = np.c_[(b.GazedObj_TopLeftX + b.GazedObj_Width / 2) / W, (b.GazedObj_TopLeftY + b.GazedObj_Height / 2) / H]
    hc = np.c_[(hb[:, 0] + hb[:, 2]) / 2, (hb[:, 1] + hb[:, 3]) / 2]
    dt, dh = np.hypot(x - tc[:, 0], y - tc[:, 1]), np.hypot(x - hc[:, 0], y - hc[:, 1])
    onh = (x >= hb[:, 0]) & (x <= hb[:, 2]) & (y >= hb[:, 1]) & (y <= hb[:, 3])
    z = np.load(hm_file(f"{'results_v6' if tag in V6 else 'results_v5'}/erasure_hm", tag, False))
    hs = np.mean([share_boxes(z[f'original/{n}'], [hb[k]]) for k, n in enumerate(IM)])
    r = dict(dist=dt.mean(), abs_bias=100 * onh.mean(), hm_bias=100 * hs, rel_bias=((dt - dh) / (dt + dh)).mean(), n=len(IM))
    for t in THR: r[f'hit{t:.2f}'] = 100 * (dt <= t).mean()
    return r

# ---------------- GazeFollow test
ANN = {d['path']: d for d in json.load(open('splits/full/test_preprocessed.json'))}; HANDS = json.load(open('testset_allhands.json'))
def boxes(path):
    d = ANN[path]; w, h = d['width'], d['height']
    return np.array([[max(0, b[0] / w - .02), max(0, b[1] / h - .02), min(1, b[2] / w + .02), min(1, b[3] / h + .02)] for b in HANDS[path]])
gap = pd.read_csv('results_v6/gf_test/points_gazeanywhere.csv'); PROMPTED = set(gap[gap.prompt_source != 'none'].image)
SEL = []
for path in HANDS:
    if path not in ANN or path not in PROMPTED: continue
    hd = ANN[path]['heads'][0]; gx, gy = np.array(hd['gazex_norm']), np.array(hd['gazey_norm']); B = boxes(path)
    inside = ((gx[:, None] >= B[:, 0]) & (gx[:, None] <= B[:, 2]) & (gy[:, None] >= B[:, 1]) & (gy[:, None] <= B[:, 3])).any()
    if not inside: SEL.append(path)
SEL = sorted(SEL); print('GazeFollow images used:', len(SEL), '(with a detected hand, no annotator point in a hand box, GazeAnywhere prompt)')
def gf(tag):
    p = centre('results_v6/gf_test', tag, True).set_index('image').loc[SEL]; D = []; z = np.load(hm_file('results_v6/gf_test', tag, True))
    for path, r in zip(SEL, p.itertuples()):
        hd = ANN[path]['heads'][0]; gx, gy = np.array(hd['gazex_norm']), np.array(hd['gazey_norm']); B = boxes(path)
        dt = np.hypot(r.pred_x - gx, r.pred_y - gy).min(); hc = np.c_[(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2]
        dh = np.hypot(r.pred_x - hc[:, 0], r.pred_y - hc[:, 1]).min()
        onh = ((r.pred_x >= B[:, 0]) & (r.pred_x <= B[:, 2]) & (r.pred_y >= B[:, 1]) & (r.pred_y <= B[:, 3])).any()
        D.append((dt, dh, onh, share_boxes(z[f'gf_test/{path}'], B)))
    D = np.array(D, float); dt, dh, onh, hs = D[:, 0], D[:, 1], D[:, 2], D[:, 3]
    r = dict(dist=dt.mean(), abs_bias=100 * onh.mean(), hm_bias=100 * hs.mean(), rel_bias=((dt - dh) / (dt + dh)).mean(), n=len(SEL))
    for t in THR: r[f'hit{t:.2f}'] = 100 * (dt <= t).mean()
    return r

rows = []
for ds, fn in (('GWI', gwi), ('GazeFollow', gf)):
    for tag, nm in PUB: rows.append(dict(dataset=ds, model=nm, retrain=False, **fn(tag)))
    for nm, tags in RET:
        # GWI outputs: results_v5 for the seed-1 retrains, results_v6 for the seed-2 runs; GazeFollow test: results_v6/gf_test for all
        tags = [t for t in tags if os.path.exists(f"{'results_v6' if t in V6 else 'results_v5'}/erasure_hm/points_{t}.csv" if ds == 'GWI' else f'results_v6/gf_test/points_{t}.csv')]
        if not tags: continue
        rr = [fn(t) for t in tags]; rows.append(dict(dataset=ds, model=f'Gaze-LLE {nm}', retrain=True, n_runs=len(tags), **{k: np.mean([x[k] for x in rr]) for k in rr[0]}))
M = pd.DataFrame(rows); M.to_csv(f'{OUT}/model_measures.csv', index=False); print(M.round(3).to_string(index=False))
C = []
for ds in ('GWI', 'GazeFollow'):
    d = M[(M.dataset == ds) & ~M.retrain]
    for b in ('abs_bias', 'hm_bias', 'rel_bias'):
        for a in ('dist', 'hit0.15', 'hit0.10'):
            r, pr = pearsonr(d[a], d[b]); rho, ps = spearmanr(d[a], d[b])
            C.append(dict(dataset=ds, bias=b, accuracy=a, pearson_r=r, p_pearson=pr, spearman_rho=rho, p_spearman=ps, n=len(d)))
C = pd.DataFrame(C)
# BH across the 12 plotted correlations (3 bias x {distance, hit0.15} x 2 datasets); the hit0.10 rows are a robustness check, corrected separately
for sub in (C.accuracy != 'hit0.10', C.accuracy == 'hit0.10'):
    p = C.loc[sub, 'p_spearman'].values; n = len(p); o = np.argsort(p); q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    Q = np.empty(n); Q[o] = np.minimum(q, 1); C.loc[sub, 'q_spearman'] = Q
C.to_csv(f'{OUT}/correlations.csv', index=False); print(C.round(3).to_string(index=False))

# ---------------- figure: rows = dataset, columns = (absolute, relative) x (distance, hit rate)
INK, INK2, BLUE = '#0b0b0b', '#52514e', '#2a78d6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 6.5, 'pdf.fonttype': 42})
ROWS = ['abs_bias', 'hm_bias', 'rel_bias']; COLS = [('GWI', 'dist'), ('GWI', 'hit0.15'), ('GazeFollow', 'dist'), ('GazeFollow', 'hit0.15')]
LAB = {'abs_bias': 'absolute, point\n(% on hand)', 'hm_bias': 'absolute, heatmap\n(% of heatmap on hand)', 'rel_bias': 'relative', 'dist': 'distance to target', 'hit0.15': 'target hit rate (%, dist. ≤ 0.15)'}
# one color + marker per model, shared legend (no per-point labels); retrains = open markers in Gaze-LLE's color
STY = {'Gaze-LLE': ('#2a78d6', 'o'), 'ViTGaze': ('#1baf7a', 's'), 'Chong': ('#e34948', 'D'), 'Sharingan': ('#9b59d0', '^'), 'GazeAnywhere': ('#eda100', 'v'),
       'PAGE ViT-S': ('#8a6d3b', 'P'), 'PAGE ViT-B': ('#52514e', 'X'), 'PAGE ViT-H+': ('#e87ba4', '*'),
       'Gaze-LLE full': ('#2a78d6', 'o'), 'Gaze-LLE random': ('#2a78d6', 's'), 'Gaze-LLE no-hand': ('#2a78d6', 'D')}
fig, axs = plt.subplots(3, 4, figsize=(6.875, 5.0))
for i, b in enumerate(ROWS):
    for j, (ds, a) in enumerate(COLS):
        ax = axs[i, j]; d = M[M.dataset == ds]
        for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
        ax.spines['left'].set_color('#bdbcb6'); ax.spines['bottom'].set_color('#bdbcb6'); ax.tick_params(length=2, color='#bdbcb6', labelsize=5.5, labelcolor=INK2)
        for r in d.itertuples():
            c, mk = STY[r.model]; ms = 5.2 if mk == '*' else 3.8
            if r.retrain: ax.plot(d.loc[r.Index, a], d.loc[r.Index, b], mk, ms=ms, mfc='white', mec=c, mew=.9, zorder=2)
            else: ax.plot(d.loc[r.Index, a], d.loc[r.Index, b], mk, ms=ms, color=c, mec='white', mew=.4, zorder=3)
        c = C[(C.dataset == ds) & (C.bias == b) & (C.accuracy == a)].iloc[0]
        pf = 'q < .001' if c.q_spearman < .001 else f'q = {c.q_spearman:.3f}'.replace('0.', '.')
        ax.text(.02, 1.02, f'r = {c.pearson_r:.2f}, ρ = {c.spearman_rho:.2f} ({pf})', transform=ax.transAxes, fontsize=5.2, color=INK2, va='bottom')
        if i == 2: ax.set_xlabel(LAB[a], fontsize=5.6, color=INK2)
        if j in (0, 2): ax.set_ylabel(LAB[b], fontsize=5.6, color=INK2)
for j, (ds, _) in enumerate(COLS[::2]):
    fig.text(.29 + .47 * j, .985, ds, ha='center', va='top', fontsize=7.5, color=INK, fontweight='bold')
from matplotlib.lines import Line2D
H_ = [Line2D([], [], ls='', marker=STY[n][1], color=STY[n][0], mec='white', mew=.4, ms=5.2 if STY[n][1] == '*' else 4.2) for _, n in PUB]
H_ += [Line2D([], [], ls='', marker=STY[f'Gaze-LLE {n}'][1], mfc='white', mec=STY[f'Gaze-LLE {n}'][0], mew=.9, ms=4.2) for n, _ in RET]
L_ = [n for _, n in PUB] + [f'Gaze-LLE {n} (retrain)' for n, _ in RET]
fig.legend(H_, L_, loc='lower center', ncol=6, frameon=False, fontsize=5.6, handletextpad=.2, columnspacing=1.0, bbox_to_anchor=(.5, 0))
fig.tight_layout(pad=.4, w_pad=.6, h_pad=1.0, rect=(0, .06, 1, .96)); fig.subplots_adjust(left=.09, right=.985)
for e in ('pdf', 'png'): fig.savefig(f'results_v6/analysis/figures_final/supp/figS_within_dataset.{e}', dpi=300)
print('saved figS_within_dataset')
