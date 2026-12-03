"""per-placement heatmap pull on the moved hand (horizontal gradient) for the ViTGaze retrains, exactly as reanalysis_v6.py's
'grad' block (same placements: positions_v2, off target/head; same share(); diff = share(moved) - share(dx+0000) in the same box).
Writes results_v6/analysis/final/gradient_hand_per_position_vitgaze.csv (models 'ViTGaze <set> (run k)'), for Fig. 6c."""
import numpy as np, pandas as pd
H, W = 600, 750
def share(hm, b):   # = reanalysis_v6.share
    hm = np.asarray(hm, np.float64); hm = hm - hm.min(); s = hm.sum(); hm = hm / s if s > 0 else hm; h, w = hm.shape; x1, y1, x2, y2 = b
    return float(hm[int(np.floor(y1 / H * h)):int(np.ceil(y2 / H * h)), int(np.floor(x1 / W * w)):int(np.ceil(x2 / W * w))].sum())
pos = pd.read_csv('gwi_gradient_h/positions_v2.csv')
hp = pos[(pos.dx != 0) & (pos.on_target == 0) & (pos.on_head == 0)].copy(); hp['grp'] = np.where(hp.image.str.contains('image1'), 'held', 'empty')
hp['bin'] = pd.cut(hp.head_dist, np.arange(100, 751, 50))
T = [('vitgaze_full', 'ViTGaze full (run 1)'), ('vitgaze_full_run2', 'ViTGaze full (run 2)'), ('vitgaze_randomctrl', 'ViTGaze random (run 1)'),
     ('vitgaze_randomctrl_run2', 'ViTGaze random (run 2)'), ('vitgaze_nohand', 'ViTGaze no-hand (run 1)'), ('vitgaze_nohand_run2', 'ViTGaze no-hand (run 2)')]
per = []
for t, nm in T:
    z = np.load(f'results_v6/grad_h/heatmaps_{t}.npz')
    for r in hp.itertuples():
        b = (r.hand_x1, r.hand_y1, r.hand_x2, r.hand_y2); a, bb = share(z[f'{r.cond}/{r.image}'], b), share(z[f'dx+0000/{r.image}'], b)
        per.append(dict(model=nm, image=r.image, scene=r.scene, grp=r.grp, bin=r.bin, dist=r.head_dist, after=a, before=bb, diff=a - bb))
D = pd.DataFrame(per); D.to_csv('results_v6/analysis/final/gradient_hand_per_position_vitgaze.csv', index=False)
print(len(hp), 'placements'); print((100 * D.groupby('model')['diff'].mean()).round(1).to_string())
