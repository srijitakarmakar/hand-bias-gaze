"""ViTGaze retrains (Table S17 and the ViTGaze rows of Table S8): every GWI number from the model outputs.
Same definitions as reanalysis_v6.py (imported from it): cell-center point on ViTGaze's native 296x296 heatmap, detected hand box,
heatmap share (shift to min 0, normalize), exact McNemar / Wilcoxon, round-2 'farther' moves, 156 hand-and-apple placements.
Run from the repository root: python paper/supp/tabS17_vitgaze_retrain/code/vitgaze_retrain_analysis.py
Writes paper/supp/tabS17_vitgaze_retrain/data/vitgaze_gwi.csv"""
import os, sys, numpy as np, pandas as pd
ROOT = '.'; os.chdir(ROOT)
OUTCSV = 'paper/supp/tabS17_vitgaze_retrain/data/vitgaze_gwi.csv'
src = open('reanalysis_v6.py').read()
exec(src.split("WHAT = sys.argv")[0])                                   # helpers: share, inbox, mcnemar, wil, hb, IMGS, HELD, BB
exec(src[src.index('def boot('):src.index("if 'f3' in WHAT")])          # r2_positions, F3SETS
TAGS = [('vitgaze', 'released'), ('vitgaze_full', 'full run 1'), ('vitgaze_full_run2', 'full run 2'),
        ('vitgaze_randomctrl', 'random run 1'), ('vitgaze_randomctrl_run2', 'random run 2'),
        ('vitgaze_nohand', 'no-hand run 1'), ('vitgaze_nohand_run2', 'no-hand run 2')]
def P(tag, st):   # cell-center read-out on the native heatmap (as reanalysis_v6.pts for 'vitgaze')
    p = pd.read_csv(f'results_v6/{st}/points_{tag}.csv').set_index(['cond', 'image']); z = np.load(f'results_v6/{st}/heatmaps_{tag}.npz'); xy = []
    for c, n in p.index:
        h = np.asarray(z[f'{c}/{n}'], np.float32); i, j = divmod(int(h.argmax()), h.shape[1]); xy.append(((j + .5) / h.shape[1], (i + .5) / h.shape[0]))
    p[['pred_x', 'pred_y']] = np.array(xy); return p, z
s2 = r2_positions(); s2 = s2[~((s2.on_target > 0) | (s2.on_head > 0))]
f4 = r2_positions(); f4 = f4[(f4.person == 'farther') & (f4.on_target == 0) & (f4.on_head == 0)]
ap = pd.read_csv('gwi_apple_ctrl/positions_v2.csv'); ap = ap[ap.cond.str.startswith('r2_')].copy(); ap['src'] = ap.cond.str[3:]
f4 = f4.merge(ap[['image', 'src', 'obj_x1', 'obj_y1', 'obj_x2', 'obj_y2', 'on_target', 'on_head']].rename(columns={'src': 'cond', 'on_target': 'a_t', 'on_head': 'a_h'}), on=['image', 'cond'])
f4 = f4[(f4.a_t == 0) & (f4.a_h == 0)]; assert len(f4) == 156
rows = []
for tag, lab in TAGS:
    p, z = P(tag, 'erasure_hm'); r = dict(tag=tag, model=lab)
    pt = {c: np.array([inbox(p.loc[(c, n)], hb(n)) for n in IMGS]) for c in ('original', 'repaste', 'erased')}
    hm = {c: np.array([share(z[f'{c}/{n}'], hb(n)) for n in IMGS]) for c in ('original', 'repaste', 'erased')}
    r.update(point_all=pt['original'].mean(), point_held=pt['original'][HELD].mean(), point_empty=pt['original'][~HELD].mean(), heatmap_all=hm['original'].mean(),
             er_point_rep=pt['repaste'].mean(), er_point_erased=pt['erased'].mean(), er_point_p=mcnemar(pt['repaste'], pt['erased'])[0],
             er_hm_rep=hm['repaste'].mean(), er_hm_erased=hm['erased'].mean(), er_hm_p=wil(hm['repaste'], hm['erased'])[0])
    q, _ = P(tag, 'r2')
    for g, sel in F3SETS[:2]:
        d = sel(s2); b = list(zip(d.hand_x1, d.hand_y1, d.hand_x2, d.hand_y2))
        bef = [inbox(q.loc[('repaste_unit', n)], bx) for n, bx in zip(d.image, b)]; aft = [inbox(q.loc[(c, n)], bx) for c, n, bx in zip(d.cond, d.image, b)]
        r.update({f'{g}_n': len(d), f'{g}_before': np.mean(bef), f'{g}_after': np.mean(aft), f'{g}_p': mcnemar(bef, aft)[0]})
    sc, _ = P(tag, 'apple_scrambled'); hb_ = list(zip(f4.hand_x1, f4.hand_y1, f4.hand_x2, f4.hand_y2)); ob = list(zip(f4.obj_x1, f4.obj_y1, f4.obj_x2, f4.obj_y2))
    r.update(hand156_before=np.mean([inbox(q.loc[('repaste_unit', n)], b) for n, b in zip(f4.image, hb_)]),
             hand156_after=np.mean([inbox(q.loc[(c, n)], b) for c, n, b in zip(f4.cond, f4.image, hb_)]),
             scr156_before=np.mean([inbox(sc.loc[('g_dx+0000', n)], b) for n, b in zip(f4.image, ob)]),
             scr156_after=np.mean([inbox(sc.loc[('r2_' + c, n)], b) for c, n, b in zip(f4.cond, f4.image, ob)]))
    rows.append(r); print(lab, 'done', flush=True)
pd.DataFrame(rows).to_csv(OUTCSV, index=False); print('wrote', OUTCSV)
