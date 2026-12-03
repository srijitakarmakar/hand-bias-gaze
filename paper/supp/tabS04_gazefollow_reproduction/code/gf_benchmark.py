"""GazeFollow-test benchmark from the v6 outputs, with GazeLLE's official metric code
(gazelle/utils.py gazefollow_auc / gazefollow_l2 = Chong's eval_on_gazefollow). Two point read-outs:
  ours  = points_<tag>.csv (what all GWI analyses use; argmax cell centre (i+.5)/n, or the model's own point)
  corner= argmax of the stored heatmap, i/n (the official GazeLLE/Chong/ViTGaze-without-dark rule)
Usage: python gf_benchmark.py tag [tag ...]  -> prints + appends results_v6/audit/gf_benchmark.csv"""
import sys, json, numpy as np, pandas as pd, torch
from multiprocessing import Pool
from sklearn.metrics import roc_auc_score
R = '.'
ANN = {d['path']: d for d in json.load(open(f'{R}/splits/full/test_preprocessed.json'))}
def auc(hm, gx, gy, h, w):
    t = np.zeros((h, w))
    for x, y in zip(gx, gy):
        if x >= 0: t[min(int(y * h), h - 1), min(int(x * w), w - 1)] = 1
    r = torch.nn.functional.interpolate(torch.tensor(hm, dtype=torch.float32)[None, None], (h, w), mode='bilinear').squeeze().numpy()
    return roc_auc_score(t.ravel(), r.ravel())
def l2(px, py, gx, gy):
    gx, gy = np.array(gx), np.array(gy); return np.hypot(px - gx.mean(), py - gy.mean()), np.hypot(px - gx, py - gy).min()
def one(a):
    key, hm, px, py = a; d = ANN[key]; h = d['heads'][0]
    r, c = divmod(int(np.argmax(hm)), hm.shape[1])
    o = l2(px, py, h['gazex_norm'], h['gazey_norm']); k = l2(c / hm.shape[1], r / hm.shape[0], h['gazex_norm'], h['gazey_norm'])
    return auc(hm, h['gazex_norm'], h['gazey_norm'], d['height'], d['width']), o[1], o[0], k[1], k[0]
if __name__ == '__main__':
    rows = []
    for tag in sys.argv[1:]:
        src = tag.split('@')[1] if '@' in tag else f'{R}/results_v6/gf_test'; tag = tag.split('@')[0]
        z = np.load(f'{src}/heatmaps_{tag}.npz'); pt = pd.read_csv(f'{src}/points_{tag}.csv'); pt = pt[np.isfinite(pt.pred_x)]
        args = [(r.image, np.asarray(z[f'{r.cond}/{r.image}'], np.float32), r.pred_x, r.pred_y) for r in pt.itertuples()]
        with Pool(32) as p: res = np.array(p.map(one, args, chunksize=20))
        m = res.mean(0); rows.append(dict(model=tag, src=src, n=len(res), auc=m[0], minl2_ours=m[1], avgl2_ours=m[2], minl2_corner=m[3], avgl2_corner=m[4]))
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    import os; f = f'{R}/results_v6/audit/gf_benchmark.csv'
    pd.DataFrame(rows).to_csv(f, mode='a', header=not os.path.exists(f), index=False)
