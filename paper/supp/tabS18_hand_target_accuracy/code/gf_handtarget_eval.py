"""Does the no-hand retrain lose accuracy where people really DO look at a hand?
GazeFollow test, Gaze-LLE released + retrains (run 1 = no suffix, seed 0; run 2 = _seed1), stored v6 heatmaps/points.

Hand boxes: MediaPipe landmarks of every detected hand (gf_erasure/landmarks.json; same detector settings as the
training-set filter), landmark extent padded by 0.02 (normalized) = the nohand filter's box definition.
Subsets (per test instance = one annotated person; target = mean of the ~10 annotator points, GazeFollow's consensus):
  on_hand    : target inside a hand box
  near_hand  : target within 0.05 of a hand box (the nohand filter radius; includes on_hand)
  ref_far    : a hand is detected but EVERY annotator point is > 0.05 from every hand box (hand visible, never the target)
  all        : all 4,782 instances
Robustness: near_hand_major = a majority of annotator points within 0.05 of a hand box.
Measures: official GazeLLE/Chong metric code (as results_v6/audit/gf_benchmark.py): AUC on the heatmap; min/avg L2 with the
official corner read-out (argmax / 64). pred_on_hand / pred_near_hand: predicted point (cell centre, as in the paper) inside /
within 0.05 of a hand box.
Tests (per run): nohand vs full on the same instances: Wilcoxon signed-rank (L2, AUC), exact McNemar (pred_on_hand).
CIs: 95% percentile bootstrap over source photographs (meta0/meta1 columns of the test annotations), 2,000 resamples.
Out: results_v6/analysis/gf_handtarget/{per_instance.csv, summary.csv, contrasts.csv, SUMMARY.md}"""
import json, os, numpy as np, pandas as pd, torch
from multiprocessing import Pool
from scipy.stats import wilcoxon, binomtest
from sklearn.metrics import roc_auc_score

R = '.'; OUT = f'{R}/results_v6/analysis/gf_handtarget'; os.makedirs(OUT, exist_ok=True)
GT = f'{R}/results_v6/gf_test'
MODELS = {'gazelle_baseline': ('released', '-'), 'gazelle_full': ('full', 1), 'gazelle_full_seed1': ('full', 2),
          'gazelle_randomctrl': ('random', 1), 'gazelle_randomctrl_seed1': ('random', 2),
          'gazelle_nohand': ('no-hand', 1), 'gazelle_nohand_seed1': ('no-hand', 2)}
ANN = {d['path']: d for d in json.load(open(f'{R}/splits/full/test_preprocessed.json'))}
LM = json.load(open(f'{R}/gf_erasure/landmarks.json'))
raw = pd.read_csv(f'{R}/splits/full/test_annotations_release.txt', header=None, index_col=False)
PHOTO = (raw[14].astype(str) + '/' + raw[15].astype(str)).groupby(raw[0]).first().to_dict()


def boxes(p):
    if p not in LM: return []
    W, H = LM[p]['W'], LM[p]['H']; out = []
    for h in LM[p]['hands']:
        L = np.array(h['landmarks_px']); x0, y0 = L.min(0); x1, y1 = L.max(0)
        out.append((max(0, x0 / W - .02), max(0, y0 / H - .02), min(1, x1 / W + .02), min(1, y1 / H + .02)))
    return out


def dist_to_box(x, y, b):
    return np.hypot(max(b[0] - x, 0, x - b[2]), max(b[1] - y, 0, y - b[3]))


def dmin(x, y, bx): return min((dist_to_box(x, y, b) for b in bx), default=np.inf)


def auc(hm, gx, gy, h, w):
    t = np.zeros((h, w))
    for x, y in zip(gx, gy):
        if x >= 0: t[min(int(y * h), h - 1), min(int(x * w), w - 1)] = 1
    r = torch.nn.functional.interpolate(torch.tensor(hm, dtype=torch.float32)[None, None], (h, w), mode='bilinear').squeeze().numpy()
    return roc_auc_score(t.ravel(), r.ravel())


def one(a):
    key, hm, px, py = a; d = ANN[key]; h = d['heads'][0]
    gx, gy = np.array(h['gazex_norm']), np.array(h['gazey_norm']); ok = gx >= 0; gx, gy = gx[ok], gy[ok]
    r, c = divmod(int(np.argmax(hm)), hm.shape[1]); cx, cy = c / hm.shape[1], r / hm.shape[0]
    return (auc(hm, h['gazex_norm'], h['gazey_norm'], d['height'], d['width']),
            np.hypot(cx - gx, cy - gy).min(), np.hypot(cx - gx.mean(), cy - gy.mean()))


def subsets():
    rows = []
    for p, d in ANN.items():
        h = d['heads'][0]; gx, gy = np.array(h['gazex_norm']), np.array(h['gazey_norm']); ok = gx >= 0; gx, gy = gx[ok], gy[ok]
        bx = boxes(p); mx, my = gx.mean(), gy.mean(); dm = dmin(mx, my, bx)
        da = np.array([dmin(x, y, bx) for x, y in zip(gx, gy)])
        rows.append(dict(path=p, photo=PHOTO.get(p, p), n_hands=len(bx), d_target_hand=dm,
                         on_hand=bool(bx) and dm == 0, near_hand=bool(bx) and dm <= .05,
                         near_hand_major=bool(bx) and (da <= .05).mean() > .5,
                         ref_far=bool(bx) and (da > .05).all()))
    return pd.DataFrame(rows).set_index('path')


def boot_ci(df, col, n=2000, seed=0):
    g = df.groupby('photo')[col].agg(['sum', 'count']); s, c = g['sum'].values, g['count'].values
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(g), (n, len(g)))
    v = s[idx].sum(1) / c[idx].sum(1); return np.percentile(v, [2.5, 97.5])


if __name__ == '__main__':
    S = subsets(); per = []
    for tag, (name, run) in MODELS.items():
        z = np.load(f'{GT}/heatmaps_{tag}.npz'); pt = pd.read_csv(f'{GT}/points_{tag}.csv')
        args = [(r.image, np.asarray(z[f'{r.cond}/{r.image}'], np.float32), r.pred_x, r.pred_y) for r in pt.itertuples()]
        with Pool(32) as pool: res = np.array(pool.map(one, args, chunksize=20))
        df = pd.DataFrame(res, columns=['auc', 'min_l2', 'avg_l2']); df['path'] = pt.image.values
        df['pred_dhand'] = [dmin(x, y, boxes(p)) for x, y, p in zip(pt.pred_x, pt.pred_y, pt.image)]
        df['pred_on_hand'] = df.pred_dhand == 0; df['pred_near_hand'] = df.pred_dhand <= .05
        df['model'], df['set'], df['run'] = tag, name, run; per.append(df.join(S, on='path'))
        print(tag, 'done', flush=True)
    P = pd.concat(per); P.to_csv(f'{OUT}/per_instance.csv', index=False)
    SUBS = ['on_hand', 'near_hand', 'near_hand_major', 'ref_far', 'all']
    rows = []
    for sub in SUBS:
        for tag, (name, run) in MODELS.items():
            d = P[(P.model == tag) & (P[sub] if sub != 'all' else True)]
            row = dict(subset=sub, model=tag, set=name, run=run, n=len(d), n_photos=d.photo.nunique())
            for m in ('auc', 'avg_l2', 'min_l2', 'pred_on_hand', 'pred_near_hand'):
                row[m] = d[m].mean(); lo, hi = boot_ci(d.assign(v=d[m].astype(float)), 'v'); row[f'{m}_lo'], row[f'{m}_hi'] = lo, hi
            rows.append(row)
    T = pd.DataFrame(rows); T.to_csv(f'{OUT}/summary.csv', index=False)
    # paired contrasts: nohand - full and random - full, within run
    C = []
    for sub in SUBS:
        for run in (1, 2):
            for other in ('no-hand', 'random'):
                a = P[(P.set == other) & (P.run == run)]; b = P[(P.set == 'full') & (P.run == run)]
                if sub != 'all': a, b = a[a[sub]], b[b[sub]]
                w = a.set_index('path').join(b.set_index('path'), rsuffix='_f'); row = dict(subset=sub, run=run, contrast=f'{other} - full', n=len(w))
                for m in ('auc', 'avg_l2', 'min_l2'):
                    dd = w[m] - w[f'{m}_f']; row[f'd_{m}'] = dd.mean()
                    lo, hi = boot_ci(w.assign(v=dd), 'v'); row[f'd_{m}_lo'], row[f'd_{m}_hi'] = lo, hi
                    row[f'p_{m}'] = wilcoxon(dd).pvalue if (dd != 0).any() else 1.0
                x, y = w.pred_on_hand.astype(bool), w.pred_on_hand_f.astype(bool); n01, n10 = int((~x & y).sum()), int((x & ~y).sum())
                row['d_pred_on_hand'] = x.mean() - y.mean(); row['p_pred_on_hand'] = binomtest(n10, n01 + n10).pvalue if n01 + n10 else 1.0
                C.append(row)
    C = pd.DataFrame(C); C.to_csv(f'{OUT}/contrasts.csv', index=False)
    f = lambda v, k=3: f'{v:.{k}f}'
    L = ['# GazeFollow test: instances whose target is on / near a hand (Gaze-LLE released + retrains)', '', __doc__, '',
         '## Subset sizes', '', '| subset | instances | photographs |', '|---|---|---|']
    for sub in SUBS:
        t = T[(T.subset == sub) & (T.model == 'gazelle_full')].iloc[0]; L.append(f'| {sub} | {t.n} | {t.n_photos} |')
    for sub in SUBS:
        L += ['', f'## {sub}', '', '| model | run | AUC | avg L2 | min L2 [95% CI] | pred on hand % | pred within 0.05 of hand % |', '|---|---|---|---|---|---|---|']
        for t in T[T.subset == sub].itertuples():
            L.append(f'| {t.set} | {t.run} | {f(t.auc)} | {f(t.avg_l2)} | {f(t.min_l2, 4)} [{f(t.min_l2_lo, 4)}, {f(t.min_l2_hi, 4)}] | '
                     f'{100 * t.pred_on_hand:.1f} | {100 * t.pred_near_hand:.1f} |')
    L += ['', '## Paired contrasts vs full (same run, same instances)', '',
          '| subset | run | contrast | n | Δ AUC (p) | Δ avg L2 (p) | Δ min L2 [95% CI] (p) | Δ pred on hand, pp (McNemar p) |', '|---|---|---|---|---|---|---|---|']
    for c in C.itertuples():
        L.append(f'| {c.subset} | {c.run} | {c.contrast} | {c.n} | {c.d_auc:+.4f} ({c.p_auc:.2g}) | {c.d_avg_l2:+.4f} ({c.p_avg_l2:.2g}) | '
                 f'{c.d_min_l2:+.4f} [{c.d_min_l2_lo:+.4f}, {c.d_min_l2_hi:+.4f}] ({c.p_min_l2:.2g}) | {100 * c.d_pred_on_hand:+.1f} ({c.p_pred_on_hand:.2g}) |')
    open(f'{OUT}/SUMMARY.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
