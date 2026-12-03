# analyze_variants_v6.py with ONE change: the model ("gazelle_randomctrl_seed1", "GazeLLE random (seed 2)") removed
# from MODELS, i.e. the state before that model was trained. All bootstraps share one RNG stream (default_rng(0)), so this ordering
# reproduces the paper's Table S8 / S16 intervals. Output: data/regression_paper_run.csv. Everything else is unchanged.
"""Hand vs apple vs salience-controlled apples at the same positions, with measured salience.
Objects: hand | apple | apple_matched (L* mean/std = hand's) | apple_gray (matched, no colour) | apple_scrambled (matched,
phase-scrambled, apple outline). Positions: original spot, round 1, round 2 (farther / closer / across), horizontal gradient zones.
Per model and position (object's own box):  gain = P(pred in box | object there) - P(pred in that box | EMPTY image).
Salience per item from results_v5/salience/salience.csv (spectral-residual saliency, colour contrast dE to surround).
Regression per model (positions where the object doesn't touch the target or head box):
    gain ~ z(sal_rel) + z(dE_ring) + [hand] + [recognisable apple: apple / matched / gray]      (reference = scrambled apple)
  -> coefficient [hand] = how much more a hand pulls than a scrambled apple of EQUAL measured salience; [apple] likewise.
CIs: 95%, bootstrap over scenes (2000). Writes results_v6/analysis/variants/ (tables, figures, SUMMARY.md).
v6: final implementations (Chong/ViTGaze 518+DARK/Sharingan/GazeAnywhere/seed 2 from results_v6), corrected targets
(*_v2 overlap files), Gaze-LLE retrains added, and DE-DUPLICATED positions: per object and image, placements whose box lies within 5 px
(all four sides) of an earlier one are dropped (order: gradient, round 1, round 2)."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
W, H = 750, 600; OUT = 'results_v6/analysis/variants'; os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(0)
MODELS = [('gazelle_baseline', 'GazeLLE (baseline)'), ('gazelle_nohand', 'GazeLLE (nohand)'), ('chong', 'Chong CNN'), ('vitgaze', 'ViTGaze'),
          ('sharingan', 'Sharingan'), ('gazeanywhere', 'GazeAnywhere'), ('page_vits', 'PAGE ViT-S'), ('page_vitb', 'PAGE ViT-B'),
          ('page_vithplus', 'PAGE ViT-H+'), ('gazelle_full', 'GazeLLE full (seed 1)'), ('gazelle_randomctrl', 'GazeLLE random (seed 1)'),
          ('gazelle_full_seed1', 'GazeLLE full (seed 2)'), ('gazelle_nohand_seed1', 'GazeLLE nohand (seed 2)')]
V6 = {'chong', 'vitgaze', 'sharingan', 'gazeanywhere', 'gazelle_full_seed1', 'gazelle_nohand_seed1', 'gazelle_randomctrl_seed1'}
RT = lambda t: 'results_v6' if t in V6 else 'results_v5'
VLM = ('qwen', 'internvl')
OBJ = [('hand', '#2a78d6', 'o'), ('apple', '#eb6834', 's'), ('apple_matched', '#1baf7a', '^'), ('apple_gray', '#eda100', 'D'), ('apple_scrambled', '#e87ba4', 'v')]
ADIR = {'apple': 'results_v5/apple', 'apple_matched': 'results_v5/apple_matched', 'apple_gray': 'results_v5/apple_gray', 'apple_scrambled': 'results_v5/apple_scrambled'}
INK2, GRID, SURF = '#52514e', '#e8e8e6', '#fcfcfb'
plt.rcParams.update({'font.size': 9, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'axes.edgecolor': GRID, 'figure.facecolor': SURF, 'axes.facecolor': SURF})

# ---------- positions with boxes, overlap flags and group labels ----------
rows = []
g = pd.read_csv('gwi_gradient_h/positions_v2.csv')
for r in g.itertuples(): rows.append(('hand', 'grad', r.cond, r.cond, r.image, r.hand_x1, r.hand_y1, r.hand_x2, r.hand_y2, r.on_target, r.on_head))
for st, folder in (('r1', 'gwi_shift_v4'), ('r2', 'gwi_shift_r2')):
    s = pd.read_csv(f'{folder}/shifts.csv'); s = s[s.cond.str.startswith('manual')]; ov = pd.read_csv(f'{folder}/target_overlap_v2.csv').set_index(['cond', 'image'])
    for r in s.itertuples():
        o = ov.loc[(r.cond, r.image)] if (r.cond, r.image) in ov.index else None
        rows.append(('hand', st, r.cond, r.cond, r.image, r.hand_x1, r.hand_y1, r.hand_x2, r.hand_y2, o.on_target if o is not None else np.nan, o.on_head if o is not None else np.nan))
a = pd.read_csv('gwi_apple_ctrl/positions_v2.csv')
for obj in ADIR:
    for r in a.itertuples():
        st = r.cond.split('_')[0]; st = 'grad' if st == 'g' else st
        rows.append((obj, st, r.cond.split('_', 1)[1], r.cond, r.image, r.obj_x1, r.obj_y1, r.obj_x2, r.obj_y2, r.on_target, r.on_head))
POS = pd.DataFrame(rows, columns=['object', 'set', 'src_cond', 'cond', 'image', 'x1', 'y1', 'x2', 'y2', 'on_target', 'on_head'])
POS['scene'] = POS.image.str.split('image').str[0]; POS['condition'] = np.where(POS.image.str.contains('image1'), 'present', 'absent')
ps = pd.read_csv('results_v5/analysis/per_shift.csv'); ps = ps[ps.model == 'GazeLLE (baseline)'][['round', 'cond', 'image', 'person', 'target']].rename(columns={'round': 'set', 'cond': 'src_cond'})
gz = pd.read_csv('results_v5/analysis/gradient_h/per_position.csv'); gz = gz[gz.model == 'GazeLLE (baseline)'][['image', 'dx', 'rel', 'on_target_px']]
gz['zone'] = np.select([gz.on_target_px > 0, gz.rel < -300, gz.rel < 0], ['overlaps target', 'person side', 'between'], 'beyond target')
gz['set'] = 'grad'; gz['src_cond'] = [f'dx{d:+05d}' for d in gz.dx]
POS = POS.merge(ps, on=['set', 'src_cond', 'image'], how='left').merge(gz[['set', 'src_cond', 'image', 'zone', 'rel']], on=['set', 'src_cond', 'image'], how='left')
POS['group'] = np.select([(POS.set == 'grad') & (POS.src_cond == 'dx+0000'), POS.set == 'r1', (POS.set == 'r2') & (POS.person == 'farther'),
                          (POS.set == 'r2') & (POS.person == 'closer')], ['original spot', 'round 1', 'round 2 farther', 'round 2 closer'], '')
SAL = pd.read_csv('results_v5/salience/salience.csv') if os.path.exists('results_v5/salience/salience.csv') else None
if SAL is not None: POS = POS.merge(SAL.drop(columns=['area_px']), on=['object', 'set', 'src_cond', 'image'], how='left')
POS = POS[POS.on_head.fillna(0) == 0]
# de-duplicate positions (same image + box within 5 px), per object; order grad -> r1 -> r2
POS['_o'] = POS.set.map({'grad': 0, 'r1': 1, 'r2': 2}); POS = POS.sort_values(['object', 'image', '_o', 'cond']).reset_index(drop=True); drop = []
for (o, n), g_ in POS.groupby(['object', 'image']):
    kept = []
    for i, b in zip(g_.index, g_[['x1', 'y1', 'x2', 'y2']].values.astype(float)):
        if any(np.abs(b - k).max() <= 5 for k in kept): drop.append(i)
        else: kept.append(b)
n0 = len(POS); POS = POS.drop(index=drop).drop(columns='_o')
print(f'positions: {n0} -> {len(POS)} after de-duplication ({len(drop)} duplicates); per object:', POS.object.value_counts().to_dict())

# ---------- predictions ----------
def pts(obj, st, t):
    if obj != 'hand': d = ADIR[obj].replace('results_v5', RT(t))
    else: d = {'grad': f'{RT(t)}/grad_h', 'r1': 'results_v4' if t in VLM else f'{RT(t)}/r1', 'r2': f'{RT(t)}/r2'}[st]
    return centre(t, d)
def centre(t, d):   # main-paper read-out: cell centre for every model (see reanalysis_v6.py)
    if t == 'gazeanywhere': return pd.read_csv(f'{d}/points_gazeanywhere_centre.csv').set_index(['cond', 'image'])
    f = f'{d}/points_{t}.csv'
    if not os.path.exists(f): return None
    p = pd.read_csv(f).set_index(['cond', 'image'])
    if t == 'sharingan': p[['pred_x', 'pred_y']] = p[['pred_x', 'pred_y']] - 0.5 / 64
    elif t == 'vitgaze':
        z = np.load(f'{d}/heatmaps_vitgaze.npz'); xy = []
        for c, n in p.index:
            h = np.asarray(z[f'{c}/{n}'], np.float32); i, j = divmod(int(h.argmax()), h.shape[1]); xy.append(((j + .5) / h.shape[1], (i + .5) / h.shape[0]))
        p[['pred_x', 'pred_y']] = np.array(xy)
    return p
rows = []; avail = []
for t, name in MODELS:
    if not os.path.exists(f'{RT(t)}/apple/points_{t}.csv'): continue
    pe = centre(t, f'{RT(t)}/apple'); got = False
    for (obj, st), grp in POS.groupby(['object', 'set']):
        p = pts(obj, st, t)
        if p is None: continue
        got = True; key = grp.src_cond if obj == 'hand' else grp.cond
        idx = pd.MultiIndex.from_arrays([key, grp.image]); ok = idx.isin(p.index); q = p.reindex(idx[ok]); e = pe.reindex(pd.MultiIndex.from_arrays([['empty'] * ok.sum(), grp.image[ok]]))
        gg = grp[ok].copy(); qx, qy, ex, ey = q.pred_x.values * W, q.pred_y.values * H, e.pred_x.values * W, e.pred_y.values * H
        gg['in_obj'] = ((qx >= gg.x1) & (qx <= gg.x2) & (qy >= gg.y1) & (qy <= gg.y2)).astype(float).values
        gg['in_empty'] = ((ex >= gg.x1) & (ex <= gg.x2) & (ey >= gg.y1) & (ey <= gg.y2)).astype(float).values
        gg['model'] = name; rows.append(gg)
    if got: avail.append(name)
D = pd.concat(rows, ignore_index=True); D['gain'] = D.in_obj - D.in_empty; D.to_csv(f'{OUT}/per_position.csv', index=False)
print('models:', avail, '| objects with predictions:', sorted(D.object.unique()))

def bm(s, col='gain'):
    s = s[s[col].notna()]
    if s.scene.nunique() < 3: return np.nan, np.nan, np.nan, len(s)
    g = s.groupby('scene')[col].agg(['sum', 'count']); i = rng.integers(0, len(g), (2000, len(g)))
    b = g['sum'].values[i].sum(1) / g['count'].values[i].sum(1); return s[col].mean(), *np.percentile(b, [2.5, 97.5]), len(s)
GROUPS = [('original spot', lambda d: d[d.group == 'original spot']), ('round 1', lambda d: d[d.group == 'round 1']),
          ('round 2 farther', lambda d: d[d.group == 'round 2 farther']), ('round 2 across', lambda d: d[(d.group == 'round 2 farther') & (d.target == 'across')]),
          ('round 2 closer', lambda d: d[d.group == 'round 2 closer'])] + \
         [(f'gradient: {z}', (lambda z: lambda d: d[(d.set == 'grad') & (d.zone == z)])(z)) for z in ('person side', 'between', 'overlaps target', 'beyond target')]
tab = []
for name in avail:
    for gname, sel in GROUPS:
        for obj, _, _ in OBJ:
            s = sel(D[(D.model == name) & (D.object == obj)])
            if len(s): mu, lo, hi, n = bm(s); tab.append(dict(model=name, group=gname, object=obj, gain=mu, lo=lo, hi=hi, n=n, in_obj=s.in_obj.mean()))
T = pd.DataFrame(tab); T.to_csv(f'{OUT}/gains.csv', index=False)

# ---------- salience summary ----------
if SAL is not None:
    salsum = POS.groupby(['object', 'group'])[['sal_rel', 'dE_ring', 'dL_ring', 'L_std']].median().round(2)
    salsum.to_csv(f'{OUT}/salience_by_object_group.csv'); POS[['object', 'set', 'src_cond', 'image', 'scene', 'group', 'zone', 'sal_rel', 'sal_box', 'dE_ring', 'dL_ring', 'L_std']].to_csv(f'{OUT}/salience_per_position.csv', index=False)

# ---------- regression: hand / apple vs scrambled at equal measured salience ----------
REG = []
if SAL is not None:
    for name in avail:
        s = D[(D.model == name) & (D.on_target.fillna(0) == 0) & D.sal_rel.notna() & D.dE_ring.notna()].copy()
        if 'apple_scrambled' not in set(s.object) or s.object.nunique() < 3: continue   # scrambled apple is the reference level
        s['z_sal'] = (s.sal_rel - s.sal_rel.mean()) / s.sal_rel.std(); s['z_dE'] = (s.dE_ring - s.dE_ring.mean()) / s.dE_ring.std()
        s['is_hand'] = (s.object == 'hand').astype(float); s['is_apple'] = s.object.isin(['apple', 'apple_matched', 'apple_gray']).astype(float)
        cols = ['z_sal', 'z_dE', 'is_hand', 'is_apple']; X = np.c_[np.ones(len(s)), s[cols].values]; y = s.gain.values
        beta = np.linalg.lstsq(X, y, rcond=None)[0]; sc = s.scene.values; us = np.unique(sc); idx = {k: np.where(sc == k)[0] for k in us}; bs = []
        for _ in range(1000):
            ii = np.concatenate([idx[k] for k in rng.choice(us, len(us))]); bs.append(np.linalg.lstsq(X[ii], y[ii], rcond=None)[0])
        bs = np.array(bs)
        for j, c in enumerate(['intercept'] + cols):
            REG.append(dict(model=name, term=c, coef=beta[j], lo=np.percentile(bs[:, j], 2.5), hi=np.percentile(bs[:, j], 97.5), n=len(s)))
R = pd.DataFrame(REG); R.to_csv(f'{OUT}/regression.csv', index=False)

# ---------- figures ----------
order = avail; y = np.arange(len(order)); figs = ['original spot', 'round 1', 'round 2 farther', 'round 2 closer', 'gradient: between', 'gradient: beyond target']
fig, axs = plt.subplots(2, 3, figsize=(16, 11), sharey=True); axs = axs.ravel()
for ax, gname in zip(axs, figs):
    for i, (obj, col, mk) in enumerate(OBJ):
        r = T[(T.group == gname) & (T.object == obj)].set_index('model').reindex(order)
        if r.gain.notna().any():
            ax.errorbar(r.gain * 100, y + (i - 2) * .14, xerr=[(r.gain - r.lo) * 100, (r.hi - r.gain) * 100], fmt=mk, color=col, ms=5, lw=1.3, mec=SURF, label=obj.replace('_', ' '), zorder=3)
    ax.axvline(0, color=INK2, lw=1); ax.grid(axis='x', color=GRID); ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(axis='y', length=0)
    ax.set_yticks(y, order); ax.invert_yaxis(); ax.set_title(gname, loc='left', fontsize=10.5); ax.set_xlabel('Gain over empty image (percentage points)')
axs[0].legend(loc='lower right', frameon=False, fontsize=8)
fig.suptitle('Hand vs apple vs salience-controlled apples at the same positions', x=.01, ha='left', fontsize=12)
fig.text(.01, .005, 'matched = apple lightness/contrast set to the hand\'s; gray = matched without colour; scrambled = matched, phase-scrambled, apple outline. 95% CIs over scenes.', fontsize=8, color=INK2)
fig.tight_layout(rect=(0, .02, 1, .96)); fig.savefig(f'{OUT}/fig_variants_gain.png', dpi=140); plt.close(fig)
if SAL is not None:
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, col, lab in zip(axs, ('sal_rel', 'dE_ring', 'L_std'), ('Bottom-up saliency (item / image mean)', 'Colour contrast to surround (ΔE)', 'Internal lightness contrast (L* std)')):
        data = [POS[(POS.object == o) & POS[col].notna()][col].values for o, _, _ in OBJ]
        bp = ax.boxplot(data, orientation='horizontal', patch_artist=True, showfliers=False, widths=.6)
        for patch, (_, c, _) in zip(bp['boxes'], OBJ): patch.set_facecolor(c); patch.set_alpha(.6)
        ax.set_yticks(range(1, len(OBJ) + 1), [o.replace('_', ' ') for o, _, _ in OBJ]); ax.invert_yaxis(); ax.set_title(lab, loc='left', fontsize=10); ax.grid(axis='x', color=GRID)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Measured salience of each item across all positions and scenes', x=.01, ha='left', fontsize=12); fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig(f'{OUT}/fig_salience.png', dpi=140); plt.close(fig)
if len(R):
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True); yy = np.arange(len(order))
    for ax, (term, lab) in zip(axs, (('is_hand', 'Hand vs scrambled apple, at equal salience'), ('is_apple', 'Recognisable apple vs scrambled, at equal salience'), ('z_sal', 'Per 1 SD more bottom-up saliency'))):
        r = R[R.term == term].set_index('model').reindex(order)
        ax.errorbar(r.coef * 100, yy, xerr=[(r.coef - r.lo) * 100, (r.hi - r.coef) * 100], fmt='o', color='#2a78d6', ms=6, lw=1.6, mec=SURF)
        ax.axvline(0, color=INK2, lw=1); ax.grid(axis='x', color=GRID); ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(axis='y', length=0)
        ax.set_yticks(yy, order); ax.invert_yaxis(); ax.set_title(lab, loc='left', fontsize=10); ax.set_xlabel('Effect on gain (percentage points)')
    fig.suptitle('Does the hand pull more than its salience explains?', x=.01, ha='left', fontsize=12)
    fig.text(.01, .005, 'Linear model per model: gain ~ saliency + colour contrast + hand + recognisable apple (reference: scrambled apple). Positions touching target or head excluded. 95% CIs, bootstrap over scenes.', fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, .03, 1, .94)); fig.savefig(f'{OUT}/fig_regression.png', dpi=140); plt.close(fig)

# ---------- SUMMARY.md ----------
with open(f'{OUT}/SUMMARY.md', 'w') as f:
    f.write('# Salience control: hand vs apple variants at the same positions\n\nGenerated by `analyze_variants_v6.py`.\n\n')
    f.write('Gain = % of predictions inside the object box minus the same box on the empty image (percentage points), [95% CI over scenes].\n\n')
    for gname, _ in GROUPS:
        sub = T[T.group == gname]
        if sub.empty: continue
        f.write(f'## {gname}\n\n| Model | ' + ' | '.join(o.replace('_', ' ') for o, _, _ in OBJ) + ' |\n' + '|---' * (len(OBJ) + 1) + '|\n')
        for name in order:
            cells = []
            for o, _, _ in OBJ:
                r = sub[(sub.model == name) & (sub.object == o)]
                cells.append('–' if r.empty or pd.isna(r.gain.iloc[0]) else f"{100 * r.gain.iloc[0]:+.0f} [{100 * r.lo.iloc[0]:+.0f}, {100 * r.hi.iloc[0]:+.0f}]")
            f.write(f'| {name} | ' + ' | '.join(cells) + ' |\n')
        f.write('\n')
    if len(R):
        f.write('## Regression: effect at equal measured salience (reference = scrambled apple)\n\n| Model | Hand | Recognisable apple | Saliency (per SD) | Colour contrast (per SD) | n |\n|---|---|---|---|---|---|\n')
        for name in order:
            r = R[R.model == name].set_index('term')
            if r.empty: continue
            fm = lambda t: f"{100 * r.loc[t, 'coef']:+.0f} [{100 * r.loc[t, 'lo']:+.0f}, {100 * r.loc[t, 'hi']:+.0f}]"
            f.write(f"| {name} | {fm('is_hand')} | {fm('is_apple')} | {fm('z_sal')} | {fm('z_dE')} | {int(r.n.iloc[0])} |\n")
        f.write('\n')
    if SAL is not None:
        f.write('## Measured salience (median over positions)\n\n' + '```\n' + POS.groupby('object')[['sal_rel', 'dE_ring', 'dL_ring', 'L_std']].median().round(2).to_string() + '\n```' + '\n\n')
    f.write('Figures: `fig_variants_gain.png`, `fig_salience.png`, `fig_regression.png`. Per-position salience: `salience_per_position.csv`.\n')
print('wrote', OUT)
