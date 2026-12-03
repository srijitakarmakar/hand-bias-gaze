"""Main-paper figures 2-6, final versions: official implementations, cell-centre point read-out for every
model, corrected scene 1/6 targets, de-duplicated positions; numbers from reanalysis_v6.py (results_v6/analysis/final/). Usage: python make_main_figs.py [examples corr gradient retrain]
Fig 2 fig_examples : one GWI photo x 7 conditions x 4 gaze models (heatmap + point). Gaze-LLE/PAGE from results_v5, ViTGaze/Chong from results_v6 (official).
Fig 3 fig_corr     : GazeFollow min L2 (results_v6/gf_test; official read-out argmax/64 for Gaze-LLE/PAGE/Chong, the runner's point for the others)
                     vs % of GWI originals with the prediction on the hand (detected box); open circles = our Gaze-LLE retrains.
Fig 4 fig_gradient : assembles the existing gradient PNGs (held vs empty; hand vs apples). TO BE REGENERATED with v6 + the annotation fix.
Fig 5 fig_retrain  : (a) GazeFollow-train hand prior (paper_notes 5.1); (b) head->hand / head->target distances (handhead_distance.csv,
                     normalized units) for the real full / randomctrl / nohand split files; (c) the retrain measures (paper_notes 5.3).
Writes results_v6/analysis/figures_final/<name>.{pdf,png}."""
import os, sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from PIL import Image
os.chdir('.'); OUT = 'results_v6/analysis/figures_final'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.linewidth': .6, 'pdf.fonttype': 42})
INK, INK2, MUTED, BLUE, ORANGE, GREY, RED, AQUA = '#0b0b0b', '#52514e', '#8a8984', '#2a78d6', '#eb6834', '#a3a29c', '#e34948', '#1baf7a'
W, H = 750, 600
BB = pd.read_csv('annotations/Bounding_boxes_out_v2.csv').set_index('ImageFile')
BLK = pd.read_csv('gwi_shift_v4/shifts.csv'); BLK = BLK[BLK.cond == 'original'].set_index('image'); IMGS = sorted(BLK.index)
def save(fig, name):
    for ext in ('pdf', 'png'): fig.savefig(f'{OUT}/{name}.{ext}', dpi=300)
    plt.close(fig); print('saved', f'{OUT}/{name}.pdf')
def style(ax):
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.spines['left'].set_color('#bdbcb6'); ax.spines['bottom'].set_color('#bdbcb6'); ax.tick_params(length=2, color='#bdbcb6', labelsize=6, labelcolor=INK2)
def overlay(ax, hm):
    hm = np.asarray(hm, np.float32); hm = (hm - hm.min()) / (np.ptp(hm) + 1e-9)
    hm = np.array(Image.fromarray(hm).resize((W // 2, H // 2), Image.BICUBIC)).clip(0, 1)
    rgba = plt.get_cmap('inferno')(hm); rgba[..., 3] = 0.75 * np.clip((hm - 0.08) / 0.6, 0, 1) ** 0.8; ax.imshow(rgba, extent=(0, W, H, 0))
V6 = {'chong', 'vitgaze', 'sharingan', 'gazeanywhere', 'gazelle_full_seed1', 'gazelle_nohand_seed1', 'gazelle_randomctrl_seed1'}
def centre_pts(tag, st):
    """points by the main-paper rule: cell centre (argmax index + .5)/grid for every model (as reanalysis_v6.py)."""
    d = f"{'results_v6' if tag in V6 else 'results_v5'}/{st}"
    if tag == 'gazeanywhere': return pd.read_csv(f'{d}/points_gazeanywhere_centre.csv').set_index(['cond', 'image'])
    p = pd.read_csv(f'{d}/points_{tag}.csv').set_index(['cond', 'image'])
    if tag == 'sharingan': p[['pred_x', 'pred_y']] = p[['pred_x', 'pred_y']] - 0.5 / 64
    elif tag == 'vitgaze':
        z = np.load(f'{d}/heatmaps_vitgaze.npz'); xy = []
        for c, n in p.index:
            h = np.asarray(z[f'{c}/{n}'], np.float32); i, j = divmod(int(h.argmax()), h.shape[1]); xy.append(((j + .5) / h.shape[1], (i + .5) / h.shape[0]))
        p[['pred_x', 'pred_y']] = np.array(xy)
    return p
def on_hand_p(p, c):
    q = p.loc[c].reindex(IMGS); b = BLK.loc[IMGS, ['hand_x1', 'hand_y1', 'hand_x2', 'hand_y2']].values
    x, y = q.pred_x.values * W, q.pred_y.values * H; return 100 * ((x >= b[:, 0]) & (x <= b[:, 2]) & (y >= b[:, 1]) & (y <= b[:, 3])).mean()
def on_hand(f, c):
    p = pd.read_csv(f); p = p[p.cond == c].set_index('image').reindex(IMGS); b = BLK.loc[IMGS, ['hand_x1', 'hand_y1', 'hand_x2', 'hand_y2']].values
    x, y = p.pred_x.values * W, p.pred_y.values * H; return 100 * ((x >= b[:, 0]) & (x <= b[:, 2]) & (y >= b[:, 1]) & (y <= b[:, 3])).mean()

# ---------------------------------------------------------------- Fig 2
def fig_examples(n='scene21image1_yes.png', dx=350):
    pos = pd.read_csv('gwi_gradient_h/positions_v2.csv'); pp = pos[(pos.image == n) & (pos.dx != 0) & (pos.on_target == 0) & (pos.on_head == 0)]
    mv = f'dx{dx:+05d}'; ac = f'g_dx{dx:+05d}'
    cols = [('Original', 'gwi_erasure_v3/original', 'erasure_hm', 'original'), ('Re-pasted', 'gwi_erasure_v3/repaste', 'erasure_hm', 'repaste'),
            ('Hand erased', 'gwi_erasure_v3/erased', 'erasure_hm', 'erased'), ('Background patch', 'gwi_bgpatch/p1', 'bgpatch', 'p1'),
            ('Moved, 360 px', 'gwi_shift_v4/v3_100', 'r1', 'v3_100'), ('Moved, 480 px', 'gwi_shift_v4/v3_220', 'r1', 'v3_220'),
            ('Moved, 525 px', f'gwi_gradient_h/{mv}', 'grad_h', mv)]   # apple columns replaced by a hand-tracking sequence
    models = [('Gaze-LLE', 'gazelle_baseline', 'results_v5'), ('ViTGaze', 'vitgaze', 'results_v6'), ('Chong', 'chong', 'results_v6'),
              ('Sharingan', 'sharingan', 'results_v6'), ('PAGE ViT-B', 'page_vitb', 'results_v5')]
    b = BB.loc[n]; tgt = (b.GazedObj_TopLeftX, b.GazedObj_TopLeftY, b.GazedObj_Width, b.GazedObj_Height)
    FW = 6.875; cw = (FW - 0.55) / len(cols); ch = cw * H / W; FH = 0.18 + ch * len(models) + 0.04 * len(models)
    fig = plt.figure(figsize=(FW, FH))
    for i, (mname, tag, root) in enumerate(models):
        for j, (title, folder, rset, cond) in enumerate(cols):
            ax = fig.add_axes([(0.55 + j * cw) / FW, (FH - 0.18 - (i + 1) * (ch + 0.04) + 0.04) / FH, (cw - 0.03) / FW, ch / FH])
            img = np.array(Image.open(f'{folder}/{n}').convert('RGB').resize((W, H))); ax.imshow(img)
            pts = centre_pts(tag, rset); hz = np.load(f'{root}/{rset}/heatmaps_{tag}.npz')
            overlay(ax, hz[f'{cond}/{n}']); x, y = pts.loc[(cond, n), ['pred_x', 'pred_y']]
            ax.add_patch(Rectangle(tgt[:2], *tgt[2:], fill=False, ec='white', lw=.6, ls=(0, (3, 2))))
            ax.plot(x * W, y * H, 'o', ms=3.5, color=RED, mec='white', mew=.6)
            if folder.endswith('p1'):
                m = np.abs(np.asarray(Image.open(f'{folder}/{n}'), int) - np.asarray(Image.open(f'gwi_bgpatch/original/{n}'), int)).sum(2) > 0
                ax.contour(np.arange(W), np.arange(H), m.astype(float), levels=[.5], colors='#ffd400', linewidths=.6)
            ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
            if i == 0: ax.set_title(title, fontsize=6.5, color=INK, pad=2)
            if j == 0: fig.text(0.5 / FW, (FH - 0.18 - (i + 1) * (ch + 0.04) + 0.04 + ch / 2) / FH, mname, ha='right', va='center', fontsize=6.5, color=INK)
    save(fig, 'fig_examples')

# ---------------------------------------------------------------- Fig 3
def gf_minl2(tag):
    ann = {d['path']: d['heads'][0] for d in json.load(open('splits/full/test_preprocessed.json'))}
    if tag.startswith('gazelle') or tag.startswith('page') or tag == 'chong':   # official eval rule: argmax index / 64
        hz = np.load(f'results_v6/gf_test/heatmaps_{tag}.npz'); L = []
        for k in hz.files:
            p = k.split('/', 1)[1]; hm = np.asarray(hz[k], np.float32); h, w = hm.shape; r, c = divmod(int(hm.argmax()), w)
            L.append(np.min(np.hypot(c / w - np.array(ann[p]['gazex_norm']), r / h - np.array(ann[p]['gazey_norm']))))
        return float(np.mean(L))
    pt = pd.read_csv(f'results_v6/gf_test/points_{tag}.csv'); pt = pt[np.isfinite(pt.pred_x)]
    return float(np.mean([np.min(np.hypot(r.pred_x - np.array(ann[r.image]['gazex_norm']), r.pred_y - np.array(ann[r.image]['gazey_norm']))) for r in pt.itertuples()]))
def fig_corr():
    M = [('Gaze-LLE', 'gazelle_baseline', 'results_v5'), ('ViTGaze', 'vitgaze', 'results_v6'), ('Chong', 'chong', 'results_v6'), ('GazeAnywhere', 'gazeanywhere', 'results_v6'),
         ('Sharingan', 'sharingan', 'results_v6'), ('PAGE ViT-S', 'page_vits', 'results_v5'), ('PAGE ViT-H+', 'page_vithplus', 'results_v5'), ('PAGE ViT-B', 'page_vitb', 'results_v5')]
    # x: GazeFollow min L2 with each repo's own evaluation rule (reproduces the published numbers; GazeAnywhere on the
    #    3,143 test images with a prompt). y: % of the 52 GWI originals with the point on the hand, main-paper cell-centre rule (final table).
    # Retrains: one point per arm = mean over the seeds available (full, no-hand: 2 seeds; random: seed 2 added automatically once run).
    R = [('full', ['gazelle_full', 'gazelle_full_seed1']), ('random', ['gazelle_randomctrl', 'gazelle_randomctrl_seed1']), ('no-hand', ['gazelle_nohand', 'gazelle_nohand_seed1'])]
    def gwi(t): p = centre_pts(t, 'erasure_hm'); return on_hand_p(p, 'original')
    def have(t): return os.path.exists(f"{'results_v6' if t in V6 or t.endswith('_seed1') else 'results_v5'}/erasure_hm/points_{t}.csv")
    rows = [(n, gf_minl2(t), gwi(t), False, 1) for n, t, r in M]
    for n, ts in R:
        ts = [t for t in ts if have(t)]; rows.append((n, np.mean([gf_minl2(t) for t in ts]), np.mean([gwi(t) for t in ts]), True, len(ts)))
    d = pd.DataFrame(rows, columns=['model', 'gf_minl2', 'gwi_on_hand', 'retrain', 'n_seeds']); d.to_csv(f'{OUT}/fig_corr_values.csv', index=False)
    pub = d[~d.retrain]; r = np.corrcoef(pub.gf_minl2, pub.gwi_on_hand)[0, 1]
    from scipy.stats import spearmanr, pearsonr; rho, p = spearmanr(pub.gf_minl2, pub.gwi_on_hand); pr = pearsonr(pub.gf_minl2, pub.gwi_on_hand)[1]; print(f'Pearson p={pr:.3f}')
    print(d.round(4).to_string(index=False)); print(f'published models: Pearson r={r:.2f}, Spearman rho={rho:.2f} (p={p:.2f})')
    fig, ax = plt.subplots(figsize=(3.25, 2.2)); style(ax)
    for rr in d.itertuples():
        ax.plot(rr.gf_minl2, rr.gwi_on_hand, 'o', ms=5, color='white' if rr.retrain else BLUE, mec=BLUE, mew=1.1, zorder=3)
    offs = {'Gaze-LLE': (0, 8, 'center'), 'ViTGaze': (-5, 3, 'right'), 'Chong': (0, -9, 'center'), 'GazeAnywhere': (5, 5), 'Sharingan': (5, -5),
            'PAGE ViT-S': (5, -6), 'PAGE ViT-H+': (0, 8, 'center'), 'PAGE ViT-B': (5, -1), 'full': (6, -7), 'random': (6, 4), 'no-hand': (6, -4)}
    for rr in d.itertuples():
        o = offs[rr.model]; ax.annotate(rr.model, (rr.gf_minl2, rr.gwi_on_hand), xytext=o[:2], textcoords='offset points', fontsize=5.6,
                                        color=BLUE if rr.retrain else INK2, ha=o[2] if len(o) > 2 else 'left', va='center')
    ax.axvline(0.040, color=MUTED, lw=.6, ls=(0, (3, 2))); ax.text(0.0395, 72, 'human\nlevel', fontsize=5.3, color=MUTED, va='top', ha='right', linespacing=1.1)
    ax.axhline(0.7, color=AQUA, lw=.6, ls=(0, (3, 2))); ax.text(0.081, 2.0, 'humans 0.7%', fontsize=5.3, color=AQUA, ha='right')
    ax.set_xlabel('GazeFollow minimum L2 (lower = more accurate)', fontsize=6.5, color=INK2); ax.set_ylabel('GWI: prediction on the hand (%)', fontsize=6.5, color=INK2)
    ax.set_xlim(0.025, 0.082); ax.set_ylim(-3, 74)
    ns = d[d.retrain].set_index('model').n_seeds; seeds = 'mean of 2 seeds' if (ns == 2).all() else 'full, no-hand: mean of 2 seeds'
    ax.legend([Line2D([], [], marker='o', ls='', ms=4.5, color=BLUE, mec=BLUE), Line2D([], [], marker='o', ls='', ms=4.5, color='white', mec=BLUE, mew=1.1)],
              ['published models', 'Gaze-LLE retrained'], loc='upper right', bbox_to_anchor=(1, 1), fontsize=5.3, frameon=True, fancybox=False, edgecolor='#bdbcb6', framealpha=1, handletextpad=.3, borderaxespad=.2, borderpad=.5)
    # correlation statistics are given in the caption, not in the plot
    fig.tight_layout(pad=.3); save(fig, 'fig_corr')

# ---------------------------------------------------------------- Fig 4
GM = [('Gaze-LLE', 'Gaze-LLE'), ('ViTGaze', 'ViTGaze'), ('GazeAnywhere', 'GazeAnywhere'), ('Chong', 'Chong'),   # Table 1 order (final, cell-center read-out)
      ('Sharingan', 'Sharingan'), ('PAGE ViT-S', 'PAGE ViT-S'), ('PAGE ViT-H+', 'PAGE ViT-H+'), ('PAGE ViT-B', 'PAGE ViT-B')]
def small_multiples(df, key, series, name, ylab, band_for):
    fig, axs = plt.subplots(2, 4, figsize=(6.875, 2.75), sharex=True, sharey=True)
    for ax, (m, lab) in zip(axs.flat, GM):
        style(ax); d = df[df.model == m]
        for k, (sv, col, slab) in enumerate(series):
            e = d[d[key] == sv].sort_values('dist')
            if not len(e): continue
            x = e.dist + (0 if key != 'grp' else (-5 if k == 0 else 5)); mk = 's' if sv == 'empty' else 'o'; sig = (e.lo > 0).values
            if sv in band_for: ax.fill_between(x, 100 * e.lo, 100 * e.hi, color=col, alpha=.15, lw=0)
            ax.plot(x, 100 * e.gap, color=col, lw=1.3 if sv in band_for else 1.0, label=slab)
            ax.plot(x[sig], 100 * e.gap[sig], mk, color=col, ms=2.6, mec=col, zorder=3)                       # filled: 95% CI excludes 0
            ax.plot(x[~sig], 100 * e.gap[~sig], mk, mfc='white', mec=col, mew=.7, ms=2.6, zorder=3)     # open: CI includes 0
        ax.axhline(0, color='#bdbcb6', lw=.6); ax.axvline(284, color=MUTED, lw=.5, ls=(0, (3, 2)))
        ax.set_title(lab, fontsize=6.8, color=INK, pad=2); ax.set_xlim(200, 700); ax.set_ylim(-5, 70); ax.set_xticks([300, 400, 500, 600])
    for ax in axs[1]: ax.set_xlabel('distance from head (px)', fontsize=6, color=INK2)
    for ax in axs[:, 0]: ax.set_ylabel(ylab, fontsize=6, color=INK2)
    h = [Line2D([], [], color=c, lw=1.2, marker='s' if sv == 'empty' else 'o', ms=3) for sv, c, _ in series] + [Line2D([], [], ls='', marker='o', mfc='white', mec=INK2, ms=3)]
    l = [sl for _, _, sl in series] + ['open marker: 95% CI includes 0']
    fig.legend(h, l, loc='upper center', ncol=len(h), frameon=False, fontsize=6.3, bbox_to_anchor=(.5, 1.0), handlelength=1.5)
    fig.tight_layout(rect=(0, 0, 1, .93), pad=.3, h_pad=.4, w_pad=.3); save(fig, name)
def fig_gradient():
    a = pd.read_csv('results_v6/analysis/final/gradient_hand.csv'); b = pd.read_csv('results_v6/analysis/final/gradient_objects.csv')   # final (reanalysis_v6.py)
    small_multiples(a, 'grp', [('held', BLUE, 'hand holding an object'), ('empty', ORANGE, 'empty hand')], 'fig_gradient_hand',
                    'pull on heatmap (pp)', band_for=('held', 'empty'))
    small_multiples(b, 'obj', [('hand', BLUE, 'hand'), ('apple', AQUA, 'apple'), ('scrambled apple', '#6250d6', 'scrambled apple'), ('gray apple', GREY, 'gray apple')],
                    'fig_gradient_objects', 'pull on heatmap (pp)', band_for=('hand',))

# ---------------------------------------------------------------- Fig 5
def fig_retrain(mean=False):
    fig = plt.figure(figsize=(6.875, 2.05))
    # (a) one comparison: target in a hand box vs what the boxes' area predicts (images with a visible hand)
    ax = fig.add_axes([0.075, 0.2, 0.10, 0.6]); style(ax)
    ax.bar([0, 1], [19.5, 2.49], width=.6, color=[BLUE, GREY])
    ax.text(0, 20.5, '19.5%', ha='center', fontsize=6, color=INK2); ax.text(1, 3.5, '2.5%', ha='center', fontsize=6, color=INK2)
    ax.annotate('', xy=(1, 6), xytext=(1, 18.5), arrowprops=dict(arrowstyle='<->', color=RED, lw=.8)); ax.text(1.12, 12, '8×', color=RED, fontsize=7, fontweight='bold', va='center')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['in hand\nbox', 'by\narea'], fontsize=5.6); ax.set_ylim(0, 24); ax.set_xlim(-.5, 1.6)
    ax.set_ylabel('target location (%)', fontsize=6, color=INK2)
    fig.text(0.005, 0.92, '(a) Targets fall on hands', fontsize=7.5, color=INK)
    # (b) one panel: distribution of (head->target - head->hand) per training set (real split files, images with a hand; normalized units).
    #     The spike at 0 = targets at the hand's distance (the old 2D density's diagonal band); the no-hand set removes it.
    hh = pd.read_csv('handhead_distance.csv'); hh = hh[hh.n_hands > 0].dropna(subset=['head_hand', 'head_gaze'])
    ax = fig.add_axes([0.29, 0.2, 0.36, 0.6]); style(ax); bins = np.arange(-.6, .6001, .01)
    for sname, lab, col, ls in (('full', 'full', '#4f8fd9', '-'), ('randomctrl', 'random', '#9bbfe9', (0, (3, 1.5))), ('nohand', 'no-hand', ORANGE, '-')):
        paths = set(pd.read_csv(f'splits/{sname}/train_annotations_release.txt', header=None, usecols=[0])[0]); d = hh[hh.path.isin(paths)]
        diff = (d.head_gaze - d.head_hand).values; near = 100 * (np.abs(diff) < .03).mean()
        ax.hist(diff, bins=bins, density=True, histtype='step', color=col, lw=1.1, ls=ls, label=f'{lab} ({near:.0f}%)')
        print(lab, 'n =', len(d), 'within 0.03: %.1f%%' % near)
    ax.axvspan(-.03, .03, color=GREY, alpha=.18, lw=0); ax.axvline(0, color=INK2, lw=.5)
    ax.set_xlim(-.6, .6); ax.set_xlabel('head→target − head→hand distance (normalized)', fontsize=6, color=INK2); ax.set_ylabel('density', fontsize=6, color=INK2)
    ax.text(-.58, ax.get_ylim()[1] * .97, 'target nearer\nthan the hand', fontsize=5, color=MUTED, va='top'); ax.text(.58, ax.get_ylim()[1] * .97, 'target farther\nthan the hand', fontsize=5, color=MUTED, va='top', ha='right')
    ax.legend(fontsize=5.3, frameon=False, loc='upper left', bbox_to_anchor=(0, .84), handlelength=1.6, title='% within ±0.03 (gray band)', title_fontsize=5)
    fig.text(0.235, 0.92, '(b) Training sets: target vs hand distance from the head', fontsize=7.5, color=INK)
    # (c) moved hands x Gaze-LLE checkpoints: heatmap-share gain on the moved hand vs head->hand distance,
    # held + empty pooled, 50 px bins (>= 15 positions from >= 5 scenes), from reanalysis_v6.py (v2 targets). Seed 1 solid, seed 2 dashed.
    ax = fig.add_axes([0.79, 0.2, 0.2, 0.6]); style(ax)
    D = pd.read_csv('results_v6/analysis/final/gradient_hand_per_position.csv'); D['b'] = (D.dist // 50) * 50 + 25
    if mean:   # one curve per training set = mean of its two runs, placement by placement; released kept
        parts = [D[D.model == 'Gaze-LLE']]
        for s in ('full', 'random', 'no-hand'):
            r = D[D.model.isin([f'Gaze-LLE {s} (seed 1)', f'Gaze-LLE {s} (seed 2)'])]
            g = r.groupby(['image', 'scene', 'grp', 'dist', 'b'], as_index=False)['diff'].agg(['mean', 'size']).reset_index()
            assert (g['size'] == 2).all(); g = g.rename(columns={'mean': 'diff'}).drop(columns='size'); g['model'] = f'Gaze-LLE {s} (mean)'; parts.append(g)
        D = pd.concat(parts, ignore_index=True)
    L = [('Gaze-LLE', 'released', GREY, '-'), ('Gaze-LLE full (seed 1)', 'full', '#4f8fd9', '-'), ('Gaze-LLE full (seed 2)', None, '#4f8fd9', (0, (3, 1.5))),
         ('Gaze-LLE random (seed 1)', 'random', '#9bbfe9', '-'), ('Gaze-LLE random (seed 2)', None, '#9bbfe9', (0, (3, 1.5))), ('Gaze-LLE no-hand (seed 1)', 'no-hand', ORANGE, '-'), ('Gaze-LLE no-hand (seed 2)', None, ORANGE, (0, (3, 1.5)))]
    rng = np.random.default_rng(0)
    def ci(s):   # 95% bootstrap over scenes (2,000 resamples of whole scenes)
        g = s.groupby('scene')['diff'].agg(['sum', 'count']); i = rng.integers(0, len(g), (2000, len(g)))
        return np.percentile(g['sum'].values[i].sum(1) / g['count'].values[i].sum(1), [2.5, 97.5])
    BAND = ('Gaze-LLE full (seed 1)', 'Gaze-LLE no-hand (seed 1)')
    if mean:
        L = [('Gaze-LLE', 'released', GREY, '-'), ('Gaze-LLE full (mean)', 'full', '#4f8fd9', '-'), ('Gaze-LLE random (mean)', 'random', '#9bbfe9', '-'), ('Gaze-LLE no-hand (mean)', 'no-hand', ORANGE, '-')]
        BAND = ('Gaze-LLE full (mean)', 'Gaze-LLE no-hand (mean)')   # the retrain contrast; seed 2 shown as the dashed line instead
    for m, lab, c, ls in L:
        d = D[D.model == m]; g = d.groupby('b').agg(gap=('diff', 'mean'), n=('diff', 'size'), sc=('scene', 'nunique')); g = g[(g.n >= 15) & (g.sc >= 5)]
        if m in BAND:
            lohi = np.array([ci(d[d.b == b]) for b in g.index]); ax.fill_between(g.index, 100 * lohi[:, 0], 100 * lohi[:, 1], color=c, alpha=.15, lw=0)
        ax.plot(g.index, 100 * g.gap, color=c, ls=ls, lw=1.1, marker='o', ms=1.8, label=lab)
    ax.axhline(0, color='#bdbcb6', lw=.6); ax.set_xlabel('distance from head (px)', fontsize=6, color=INK2); ax.set_ylabel('pull on heatmap (pp)', fontsize=6, color=INK2)
    ax.set_xlim(200, 700); ax.set_ylim(-5, 70); ax.set_xticks([300, 400, 500, 600])   # same axes as Figs. 4 and 5
    ax.legend(fontsize=5.1, frameon=False, ncol=1, loc='upper left', handlelength=1.4); (None if mean else ax.text(.98, .03, 'mean of 2 runs; bands: 95% CI (scenes)' if mean else 'dashed: run 2; bands: 95% CI (scenes)', transform=ax.transAxes, ha='right', fontsize=4.8, color=INK2))
    fig.text(0.745, 0.92, '(c) Retrains: moved hands', fontsize=7.5, color=INK)
    save(fig, 'fig_retrain_mean' if mean else 'fig_retrain')
def fig_retrain_mean(): fig_retrain(mean=True)

if __name__ == '__main__':
    todo = sys.argv[1:] or ['examples', 'corr', 'gradient', 'retrain']
    for t in todo: globals()[f'fig_{t}']()
