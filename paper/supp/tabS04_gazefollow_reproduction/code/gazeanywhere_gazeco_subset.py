"""Table S4, GazeAnywhere row: GazeFollow-test benchmark on the instances that have an official Gaze-Co appearance prompt
(prompt_source == 'gazeco' in points_gazeanywhere.csv). The paper's number (.958 / .102 / .054 on 2,436
instances) was computed inline, without a saved script. Uses the metric functions of results_v6/audit/gf_benchmark.py (GazeLLE/Chong
official metric code) and GazeAnywhere's own read-out (its stored point = DARK), i.e. the 'ours' columns of gf_benchmark.py.
Run from the repository root: python paper/supp/tabS04_gazefollow_reproduction/code/gazeanywhere_gazeco_subset.py"""
import sys, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, 'results_v6/audit')
from gf_benchmark import one   # (key, heatmap, px, py) -> auc, minl2_ours, avgl2_ours, minl2_corner, avgl2_corner
R = 'results_v6/gf_test'
if __name__ == '__main__':
    z = np.load(f'{R}/heatmaps_gazeanywhere.npz'); pt = pd.read_csv(f'{R}/points_gazeanywhere.csv'); pt = pt[np.isfinite(pt.pred_x)]
    for name, sub in (('Gaze-Co prompt subset', pt[pt.prompt_source == 'gazeco']), ('all instances with a prompt', pt)):
        args = [(r.image, np.asarray(z[f'{r.cond}/{r.image}'], np.float32), r.pred_x, r.pred_y) for r in sub.itertuples()]
        with Pool(32) as p: res = np.array(p.map(one, args, chunksize=20))
        m = res.mean(0); print(f'{name}: n={len(res)}  AUC={m[0]:.3f}  avg L2={m[2]:.3f}  min L2={m[1]:.3f}')
