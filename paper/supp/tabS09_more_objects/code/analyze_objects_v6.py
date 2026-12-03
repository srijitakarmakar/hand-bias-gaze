"""Object analysis for the new object sets: is the pull specific to hands, to things people hold (mug, phone),
or to any object / salient patch (plant, scrambled versions, square noise)? Extends reanalysis_v6.py (F4, object gradient) and
analyze_variants_v6.py (gain over empty, equal-salience regression) with the same definitions:
  - targets: annotations/Bounding_boxes_out_v2.csv (flags in positions_v2.csv for hand/apple; new sets' positions.csv computed with v2;
    the generator's flags reproduce gwi_apple_ctrl/positions_v2.csv exactly);
  - point measure = read-out point inside the item's own box; heatmap share as reanalysis_v6.share;
  - de-duplication: per item and image, a placement whose box lies within 5 px (all sides) of an earlier one is dropped (grad -> r1 -> r2);
  - CIs: 95% bootstrap over scenes. Model outputs: Gaze-LLE/PAGE apple from results_v5, the rest and every new set from results_v6.
Items: hand | apple, mug, plant, phone, each plain / matched / gray / scrambled | noise_square (shared).
Outputs (results_v6/analysis/objects/):
  f4_objects.csv / .md      round-2 'farther' positions, before (item at the hand's original spot) -> after (moved), point measure.
                            Common position set: hand AND every item off target/head (n reported) + per-item sets.
  gains.csv                 gain over the empty image per item x position group (original spot, round 1, round 2 farther/closer, gradient moved)
  regression.csv            gain ~ z(saliency) + z(colour contrast) + [hand] + [apple] + [mug] + [plant] + [phone]  (recognisable = plain/matched/gray;
                            reference = all scrambled versions + noise square), with contrasts held (mug, phone) - not held (plant) and hand - held objects
  gradient_objects.csv      heatmap-share change (moved - original spot) by head-distance bin, plain items + noise
  SUMMARY.md, fig_f4_objects.png, fig_regression_objects.png
Read-out: cell centre for every model (Sharingan -0.5/64, ViTGaze argmax centre of its map, GazeAnywhere points_gazeanywhere_centre.csv).
Usage: python analyze_objects_v6.py   (uses whatever model outputs exist; re-run when all models are in)"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
W, H = 750, 600; OUT = 'results_v6/analysis/objects'; os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(0)
V6 = {'chong', 'vitgaze', 'sharingan', 'gazeanywhere', 'gazelle_full_seed1', 'gazelle_nohand_seed1', 'gazelle_randomctrl_seed1'}
MODELS = [('gazelle_baseline', 'Gaze-LLE'), ('vitgaze', 'ViTGaze'), ('chong', 'Chong'), ('sharingan', 'Sharingan'), ('gazeanywhere', 'GazeAnywhere'),
          ('page_vits', 'PAGE ViT-S'), ('page_vitb', 'PAGE ViT-B'), ('page_vithplus', 'PAGE ViT-H+'),
          ('gazelle_full', 'Gaze-LLE full (seed 1)'), ('gazelle_randomctrl', 'Gaze-LLE random (seed 1)'), ('gazelle_nohand', 'Gaze-LLE no-hand (seed 1)'),
          ('gazelle_full_seed1', 'Gaze-LLE full (seed 2)'), ('gazelle_nohand_seed1', 'Gaze-LLE no-hand (seed 2)'), ('gazelle_randomctrl_seed1', 'Gaze-LLE random (seed 2)')]
OBJS = ['apple', 'mug', 'plant', 'phone']; VERS = ['', '_matched', '_gray', '_scrambled']
ITEMS = [o + v for o in OBJS for v in VERS] + ['noise_square']
def item_dir(it, tag):   # result folder of an item set
    if it.startswith('apple'): return f"{'results_v6' if tag in V6 else 'results_v5'}/{it}"
    return f'results_v6/{it}'
def pos_file(it):
    if it.startswith('apple'): return 'gwi_apple_ctrl/positions_v2.csv'
    if it == 'noise_square': return 'gwi_noise_square/positions.csv'
    o, v = (it.split('_') + ['ctrl'])[:2]; return f'gwi_{o}_{v}/positions.csv'
def hroot(tag): return 'results_v6' if tag in V6 else 'results_v5'
def load_pts(d, tag):   # main-paper read-out = cell centre for every model; = analyze_variants_v6.centre
    if tag == 'gazeanywhere':
        f = f'{d}/points_gazeanywhere_centre.csv'; return pd.read_csv(f).set_index(['cond', 'image']) if os.path.exists(f) else None
    f = f'{d}/points_{tag}.csv'
    if not os.path.exists(f): return None
    p = pd.read_csv(f).set_index(['cond', 'image'])
    if tag == 'sharingan': p[['pred_x', 'pred_y']] = p[['pred_x', 'pred_y']] - 0.5 / 64
    elif tag == 'vitgaze':
        z = np.load(f'{d}/heatmaps_vitgaze.npz'); xy = []
        for c, n in p.index:
            h = np.asarray(z[f'{c}/{n}'], np.float32); i, j = divmod(int(h.argmax()), h.shape[1]); xy.append(((j + .5) / h.shape[1], (i + .5) / h.shape[0]))
        p[['pred_x', 'pred_y']] = np.array(xy)
    return p
def inbox(px, py, b): return np.isfinite(px) & (b[0] <= px * W) & (px * W <= b[2]) & (b[1] <= py * H) & (py * H <= b[3])
def share(hm, b):   # = reanalysis_v6.share
    hm = np.asarray(hm, np.float64); hm = hm - hm.min(); s = hm.sum(); hm = hm / s if s > 0 else hm; h, w = hm.shape; x1, y1, x2, y2 = b
    return float(hm[int(np.floor(y1 / H * h)):int(np.ceil(y2 / H * h)), int(np.floor(x1 / W * w)):int(np.ceil(x2 / W * w))].sum())
def boot(df, col, n=2000, seed=0):
    g = df.groupby('scene')[col].agg(['sum', 'count']); i = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    return np.percentile(g['sum'].values[i].sum(1) / g['count'].values[i].sum(1), [2.5, 97.5])
def r2_positions():   # = reanalysis_v6.r2_positions
    s = pd.read_csv('gwi_shift_r2/shifts.csv'); s = s[s.cond.str.startswith('manual')].copy(); T = 5
    dh, db = s.head_change, s.body_change
    s['person'] = np.select([(dh >= -T) & (db >= -T) & ((dh > T) | (db > T)), (dh <= T) & (db <= T) & ((dh < -T) | (db < -T)),
                             (dh.abs() <= T) & (db.abs() <= T)], ['farther', 'closer', 'none'], 'mixed')
    ov = pd.read_csv('gwi_shift_r2/target_overlap_v2.csv')[['cond', 'image', 'on_target', 'on_head']]
    return s.merge(ov, on=['cond', 'image'], how='left')

# models available: need Gaze-LLE/PAGE-style outputs for at least one new set
PF = lambda t: f'points_{t}_centre.csv' if t == 'gazeanywhere' else f'points_{t}.csv'
avail = [(t, n) for t, n in MODELS if os.path.exists(f'results_v6/mug/{PF(t)}') and os.path.exists(f'{hroot(t)}/r2/{PF(t)}')]
print('models with object results:', [n for _, n in avail])
present = lambda it, t: os.path.exists(f'{item_dir(it, t)}/{PF(t)}')

# ------------------------------------------------------------------ 1. Finding 4 extended (round 2 farther, before -> after)
s = r2_positions(); s = s[(s.person == 'farther') & (s.on_target == 0) & (s.on_head == 0)].copy(); s['src'] = s.cond
P = {it: pd.read_csv(pos_file(it)).query("cond.str.startswith('r2_')", engine='python').assign(src=lambda d: d.cond.str[3:]).set_index(['image', 'src']) for it in ITEMS}
ok_all = np.ones(len(s), bool)
for it in ITEMS:
    q = P[it].reindex(pd.MultiIndex.from_arrays([s.image, s.src])); ok_all &= ((q.on_target.values == 0) & (q.on_head.values == 0))
print(f'F4: {len(s)} round-2 farther hand positions off target/head; common set (every item also off target/head): {int(ok_all.sum())}')
rows = []
for t, nm in avail:
    ph = load_pts(f'{hroot(t)}/r2', t)
    for setname, mask in (('common', ok_all),):
        d = s[mask]; hb = np.c_[d.hand_x1, d.hand_y1, d.hand_x2, d.hand_y2].T
        bq = ph.reindex(pd.MultiIndex.from_arrays([['repaste_unit'] * len(d), d.image])); aq = ph.reindex(pd.MultiIndex.from_arrays([d.cond, d.image]))
        rows.append(dict(model=nm, set=setname, item='hand', n=len(d), before=inbox(bq.pred_x.values, bq.pred_y.values, hb).mean(), after=inbox(aq.pred_x.values, aq.pred_y.values, hb).mean()))
    for it in ITEMS:
        if not present(it, t): continue
        pi = load_pts(item_dir(it, t), t); q = P[it].reindex(pd.MultiIndex.from_arrays([s.image, s.src]))
        own = ((q.on_target.values == 0) & (q.on_head.values == 0))
        for setname, mask in (('common', ok_all), ('own', own)):
            d, qq = s[mask], q[mask]; ob = np.c_[qq.obj_x1, qq.obj_y1, qq.obj_x2, qq.obj_y2].T
            bq = pi.reindex(pd.MultiIndex.from_arrays([['g_dx+0000'] * len(d), d.image])); aq = pi.reindex(pd.MultiIndex.from_arrays(['r2_' + d.cond, d.image]))
            b, a = inbox(bq.pred_x.values, bq.pred_y.values, ob), inbox(aq.pred_x.values, aq.pred_y.values, ob)
            dd = pd.DataFrame(dict(scene=d.scene.values, gain=a.astype(float) - b)); lo, hi = boot(dd, 'gain')
            rows.append(dict(model=nm, set=setname, item=it, n=len(d), before=b.mean(), after=a.mean(), gain=dd.gain.mean(), lo=lo, hi=hi))
F4 = pd.DataFrame(rows); F4.to_csv(f'{OUT}/f4_objects.csv', index=False)

# ------------------------------------------------------------------ 2. gain over the empty image, by position group (de-duplicated)
rows = []
g = pd.read_csv('gwi_gradient_h/positions_v2.csv')
for r in g.itertuples(): rows.append(('hand', 'grad', r.cond, r.cond, r.image, r.hand_x1, r.hand_y1, r.hand_x2, r.hand_y2, r.on_target, r.on_head, r.head_dist))
for st, folder in (('r1', 'gwi_shift_v4'), ('r2', 'gwi_shift_r2')):
    sh = pd.read_csv(f'{folder}/shifts.csv'); sh = sh[sh.cond.str.startswith('manual')]; ov = pd.read_csv(f'{folder}/target_overlap_v2.csv').set_index(['cond', 'image'])
    for r in sh.itertuples():
        o = ov.loc[(r.cond, r.image)] if (r.cond, r.image) in ov.index else None
        rows.append(('hand', st, r.cond, r.cond, r.image, r.hand_x1, r.hand_y1, r.hand_x2, r.hand_y2, o.on_target if o is not None else np.nan, o.on_head if o is not None else np.nan, np.nan))
hd = g.set_index(['image', 'cond']).head_dist   # head distance of the hand at the same dx (objects share the hand's centroid shift)
for it in ITEMS:
    for r in pd.read_csv(pos_file(it)).itertuples():
        st = r.cond.split('_')[0]; st = 'grad' if st == 'g' else st; src = r.cond.split('_', 1)[1]
        rows.append((it, st, src, r.cond, r.image, r.obj_x1, r.obj_y1, r.obj_x2, r.obj_y2, r.on_target, r.on_head, hd.get((r.image, src), np.nan) if st == 'grad' else np.nan))
POS = pd.DataFrame(rows, columns=['item', 'set', 'src_cond', 'cond', 'image', 'x1', 'y1', 'x2', 'y2', 'on_target', 'on_head', 'head_dist'])
POS['scene'] = POS.image.str.split('image').str[0]
r2p = r2_positions()[['cond', 'image', 'person']].rename(columns={'cond': 'src_cond'}); r2p['set'] = 'r2'
POS = POS.merge(r2p, on=['set', 'src_cond', 'image'], how='left')
POS['group'] = np.select([(POS.set == 'grad') & (POS.src_cond == 'dx+0000'), POS.set == 'r1', (POS.set == 'r2') & (POS.person == 'farther'),
                          (POS.set == 'r2') & (POS.person == 'closer'), POS.set == 'grad'], ['original spot', 'round 1', 'round 2 farther', 'round 2 closer', 'gradient moved'], '')
SAL = pd.concat([pd.read_csv('results_v5/salience/salience.csv'), pd.read_csv('results_v6/salience_objects/salience.csv')], ignore_index=True)
SAL['object'] = SAL.object.replace({o + '_ctrl': o for o in OBJS})
POS = POS.merge(SAL.drop(columns=['area_px']).rename(columns={'object': 'item'}), on=['item', 'set', 'src_cond', 'image'], how='left')
POS = POS[POS.on_head.fillna(0) == 0]
POS['_o'] = POS.set.map({'grad': 0, 'r1': 1, 'r2': 2}); POS = POS.sort_values(['item', 'image', '_o', 'cond']).reset_index(drop=True); drop = []
for (o, n), g_ in POS.groupby(['item', 'image']):
    kept = []
    for i, b in zip(g_.index, g_[['x1', 'y1', 'x2', 'y2']].values.astype(float)):
        if any(np.abs(b - k).max() <= 5 for k in kept): drop.append(i)
        else: kept.append(b)
n0 = len(POS); POS = POS.drop(index=drop).drop(columns='_o')
print(f'positions: {n0} -> {len(POS)} after de-duplication; per item:', POS.groupby('item').size().to_dict())

rows = []
for t, nm in avail:
    pe = load_pts(f"{'results_v6' if t in V6 else 'results_v5'}/apple", t)
    for (it, st), grp in POS.groupby(['item', 'set']):
        if it == 'hand': p = load_pts({'grad': f'{hroot(t)}/grad_h', 'r1': f'{hroot(t)}/r1', 'r2': f'{hroot(t)}/r2'}[st], t); key = grp.src_cond
        else: p = load_pts(item_dir(it, t), t) if present(it, t) else None; key = grp.cond
        if p is None: continue
        q = p.reindex(pd.MultiIndex.from_arrays([key, grp.image])); e = pe.reindex(pd.MultiIndex.from_arrays([['empty'] * len(grp), grp.image]))
        b = grp[['x1', 'y1', 'x2', 'y2']].values.T; gg = grp.copy()
        gg['in_obj'] = inbox(q.pred_x.values, q.pred_y.values, b).astype(float); gg['in_empty'] = inbox(e.pred_x.values, e.pred_y.values, b).astype(float)
        gg.loc[q.pred_x.isna().values, 'in_obj'] = np.nan; gg['model'] = nm; rows.append(gg)
D = pd.concat(rows, ignore_index=True); D['gain'] = D.in_obj - D.in_empty; D.to_csv(f'{OUT}/per_position.csv', index=False)
tab = []
for (nm, it, gname), s_ in D[D.group != ''].groupby(['model', 'item', 'group']):
    s_ = s_[s_.gain.notna() & (s_.on_target.fillna(0) == 0)]
    if s_.scene.nunique() < 3: continue
    lo, hi = boot(s_, 'gain'); tab.append(dict(model=nm, item=it, group=gname, gain=s_.gain.mean(), lo=lo, hi=hi, n=len(s_), in_obj=s_.in_obj.mean()))
T = pd.DataFrame(tab); T.to_csv(f'{OUT}/gains.csv', index=False)

# ------------------------------------------------------------------ 3. equal-salience regression with object categories
TERMS = ['z_sal', 'z_dE', 'is_hand', 'is_apple', 'is_mug', 'is_plant', 'is_phone']
CONTRASTS = {'held_minus_plant': lambda b: (b['is_mug'] + b['is_phone']) / 2 - b['is_plant'], 'hand_minus_held': lambda b: b['is_hand'] - (b['is_mug'] + b['is_phone']) / 2,
             'hand_minus_apple': lambda b: b['is_hand'] - b['is_apple']}
REG = []
for t, nm in avail:
    s_ = D[(D.model == nm) & (D.on_target.fillna(0) == 0) & D.sal_rel.notna() & D.dE_ring.notna() & D.gain.notna()].copy()
    if s_.item.nunique() < 10: continue
    s_['z_sal'] = (s_.sal_rel - s_.sal_rel.mean()) / s_.sal_rel.std(); s_['z_dE'] = (s_.dE_ring - s_.dE_ring.mean()) / s_.dE_ring.std()
    s_['is_hand'] = (s_.item == 'hand').astype(float)
    for o in OBJS: s_[f'is_{o}'] = s_.item.isin([o, f'{o}_matched', f'{o}_gray']).astype(float)
    X = np.c_[np.ones(len(s_)), s_[TERMS].values]; y = s_.gain.values; beta = np.linalg.lstsq(X, y, rcond=None)[0]
    sc = s_.scene.values; us = np.unique(sc); idx = {k: np.where(sc == k)[0] for k in us}; bs = []
    for _ in range(1000):
        ii = np.concatenate([idx[k] for k in rng.choice(us, len(us))]); bs.append(np.linalg.lstsq(X[ii], y[ii], rcond=None)[0])
    bs = np.array(bs); names = ['intercept'] + TERMS
    for j, c in enumerate(names): REG.append(dict(model=nm, term=c, coef=beta[j], lo=np.percentile(bs[:, j], 2.5), hi=np.percentile(bs[:, j], 97.5), n=len(s_)))
    bd, bsd = dict(zip(names, beta)), [dict(zip(names, b)) for b in bs]
    for c, f in CONTRASTS.items():
        v = np.array([f(b) for b in bsd]); REG.append(dict(model=nm, term=c, coef=f(bd), lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5), n=len(s_)))
R = pd.DataFrame(REG); R.to_csv(f'{OUT}/regression.csv', index=False)

# ------------------------------------------------------------------ 4. objects gradient (heatmap share, moved - original spot, by head distance)
gp = pd.read_csv('gwi_gradient_h/positions_v2.csv'); GITEMS = ['hand'] + OBJS + ['noise_square']
M = gp[(gp.dx != 0) & (gp.on_target == 0) & (gp.on_head == 0)][['image', 'scene', 'cond', 'dx', 'head_dist', 'hand_x1', 'hand_y1', 'hand_x2', 'hand_y2']].copy()
for it in GITEMS[1:]:
    q = pd.read_csv(pos_file(it)); q = q[q.cond.str.startswith('g_')].assign(cond=lambda d: d.cond.str[2:])
    M = M.merge(q[['image', 'cond', 'obj_x1', 'obj_y1', 'obj_x2', 'obj_y2', 'on_target', 'on_head']].rename(columns=lambda c: f'{it}:{c}' if c not in ('image', 'cond') else c), on=['image', 'cond'])
    M = M[(M[f'{it}:on_target'] == 0) & (M[f'{it}:on_head'] == 0)]
M['bin'] = pd.cut(M.head_dist, np.arange(100, 751, 50)); print(f'object gradient: {len(M)} positions (hand and every plain item + noise off target/head)')
rows = []
for t, nm in avail:
    for it in GITEMS:
        d_ = f'{hroot(t)}/grad_h' if it == 'hand' else item_dir(it, t); f = f'{d_}/heatmaps_{t}.npz'
        if not os.path.exists(f): continue
        z = np.load(f); pre = '' if it == 'hand' else 'g_'
        cols = ['hand_x1', 'hand_y1', 'hand_x2', 'hand_y2'] if it == 'hand' else [f'{it}:obj_{k}' for k in ('x1', 'y1', 'x2', 'y2')]
        dd = pd.DataFrame([(r.scene, r.bin, share(z[f'{pre}{r.cond}/{r.image}'], b) - share(z[f'{pre}dx+0000/{r.image}'], b))
                           for r, b in zip(M.itertuples(), M[cols].values)], columns=['scene', 'bin', 'diff'])
        for iv, s_ in dd.groupby('bin', observed=True):
            if len(s_) < 15 or s_.scene.nunique() < 5: continue
            lo, hi = boot(s_, 'diff'); rows.append(dict(model=nm, item=it, dist=iv.mid, gap=s_['diff'].mean(), lo=lo, hi=hi, n=len(s_), scenes=s_.scene.nunique()))
G = pd.DataFrame(rows); G.to_csv(f'{OUT}/gradient_objects.csv', index=False)

# ------------------------------------------------------------------ figures + SUMMARY
INK2, GRID, SURF = '#52514e', '#e8e8e6', '#fcfcfb'
COL = {'hand': '#2a78d6', 'apple': '#eb6834', 'mug': '#c0392b', 'plant': '#1baf7a', 'phone': '#7a5cc7', 'noise_square': '#8c8c8c'}
plt.rcParams.update({'font.size': 9, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'axes.edgecolor': GRID, 'figure.facecolor': SURF, 'axes.facecolor': SURF})
order = [n for _, n in avail]; yy = np.arange(len(order))
c4 = F4[F4.set == 'common']
if len(c4):
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(order) + 1.6)); its = ['hand', 'apple', 'mug', 'plant', 'phone', 'noise_square']
    for i, it in enumerate(its):
        r = c4[c4.item == it].set_index('model').reindex(order)
        ax.scatter(r.after * 100, yy + (i - 2.5) * .12, color=COL[it], s=26, label=it.replace('_', ' '), zorder=3)
        ax.scatter(r.before * 100, yy + (i - 2.5) * .12, color=COL[it], s=10, marker='|', zorder=3)
    ax.set_yticks(yy, order); ax.invert_yaxis(); ax.grid(axis='x', color=GRID); ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.set_xlabel('% of predictions in the item box after the move (tick = before, item at the hand\'s original spot)'); ax.legend(frameon=False, fontsize=8, ncol=6, loc='upper center', bbox_to_anchor=(.5, 1.08))
    fig.tight_layout(); fig.savefig(f'{OUT}/fig_f4_objects.png', dpi=140); plt.close(fig)
if len(R):
    terms = [('is_hand', 'Hand'), ('is_apple', 'Apple'), ('is_mug', 'Mug'), ('is_phone', 'Phone'), ('is_plant', 'Plant'), ('held_minus_plant', 'Held (mug, phone) − plant')]
    fig, axs = plt.subplots(1, len(terms), figsize=(3 * len(terms), 0.4 * len(order) + 1.8), sharey=True)
    for ax, (term, lab) in zip(axs, terms):
        r = R[R.term == term].set_index('model').reindex(order)
        ax.errorbar(r.coef * 100, yy, xerr=[(r.coef - r.lo) * 100, (r.hi - r.coef) * 100], fmt='o', color='#2a78d6', ms=5, lw=1.4, mec=SURF)
        ax.axvline(0, color=INK2, lw=1); ax.grid(axis='x', color=GRID); ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(axis='y', length=0)
        ax.set_yticks(yy, order); ax.invert_yaxis(); ax.set_title(lab, loc='left', fontsize=10); ax.set_xlabel('pp of gain')
    fig.suptitle('Pull at equal measured salience (reference: scrambled items + noise square)', x=.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(f'{OUT}/fig_regression_objects.png', dpi=140); plt.close(fig)
fm = lambda v, lo, hi: f'{100 * v:+.0f} [{100 * lo:+.0f}, {100 * hi:+.0f}]'
with open(f'{OUT}/SUMMARY.md', 'w') as f:
    f.write('# Objects: hand vs apple / mug / plant / phone (+ matched, gray, scrambled) and square noise\n\nGenerated by `analyze_objects_v6.py`. '
            f'Models so far: {", ".join(order)}.\n\n')
    f.write(f'## Finding 4 extended: round 2 farther, before → after (point in item box), common set n = {int(ok_all.sum())}\n\n')
    its = ['hand'] + ITEMS; f.write('| Model | ' + ' | '.join(i.replace('_', ' ') for i in its) + ' |\n' + '|---' * (len(its) + 1) + '|\n')
    for nm in order:
        cells = []
        for it in its:
            r = c4[(c4.model == nm) & (c4.item == it)]
            cells.append('–' if r.empty else f'{100 * r.before.iloc[0]:.0f}→{100 * r.after.iloc[0]:.0f}')
        f.write(f'| {nm} | ' + ' | '.join(cells) + ' |\n')
    f.write('\n## Regression (gain in pp at equal saliency and colour contrast; reference = scrambled items + noise square)\n\n'
            '| Model | Hand | Apple | Mug | Plant | Phone | Held − plant | Hand − held | Saliency/SD | Contrast/SD | n |\n|---|---|---|---|---|---|---|---|---|---|---|\n')
    for nm in (order if len(R) else []):
        r = R[R.model == nm].set_index('term')
        if r.empty: continue
        g_ = lambda t: fm(r.loc[t, 'coef'], r.loc[t, 'lo'], r.loc[t, 'hi'])
        f.write(f"| {nm} | {g_('is_hand')} | {g_('is_apple')} | {g_('is_mug')} | {g_('is_plant')} | {g_('is_phone')} | {g_('held_minus_plant')} | {g_('hand_minus_held')} | {g_('z_sal')} | {g_('z_dE')} | {int(r.n.iloc[0])} |\n")
    f.write('\n## Gain over the empty image (pp), plain items + noise, by position group\n\n')
    for gname in ['original spot', 'round 1', 'round 2 farther', 'round 2 closer', 'gradient moved']:
        sub = T[T.group == gname]; its2 = ['hand', 'apple', 'mug', 'plant', 'phone', 'noise_square']
        f.write(f'### {gname}\n\n| Model | ' + ' | '.join(i.replace('_', ' ') for i in its2) + ' |\n' + '|---' * (len(its2) + 1) + '|\n')
        for nm in order:
            cells = []
            for it in its2:
                r = sub[(sub.model == nm) & (sub.item == it)]
                cells.append('–' if r.empty else fm(r.gain.iloc[0], r.lo.iloc[0], r.hi.iloc[0]))
            f.write(f'| {nm} | ' + ' | '.join(cells) + ' |\n')
        f.write('\n')
    f.write('Files: f4_objects.csv (common + per-item sets, with bootstrap CI of the gain), gains.csv (all 17 items), regression.csv, gradient_objects.csv, per_position.csv; '
            'figures fig_f4_objects.png, fig_regression_objects.png.\n')
print(open(f'{OUT}/SUMMARY.md').read())
