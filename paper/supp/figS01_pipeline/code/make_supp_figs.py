"""Supplementary figures. Usage: python make_supp_figs.py [pipeline readout]
S-pipeline: one GWI photo through the editing pipeline (MediaPipe landmarks -> SAM hand + held-object masks -> 7-px-dilated erase mask
            -> LaMa) and the edits built from the same masks (re-pasted, background patch, moved hand, apple and its variants).
S-readout : heatmap -> point read-out rules (cell centre = ours; cell corner = Gaze-LLE/Chong/PAGE eval code; (i+1)/64 = Sharingan;
            DARK = ViTGaze/GazeAnywhere) on Chong scene 25 (the image that flips Chong's erasure q) and one GazeAnywhere example.
Writes results_v6/analysis/figures_final/supp/<name>.{pdf,png}."""
import os, sys, json, numpy as np, pandas as pd, cv2, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from PIL import Image
os.chdir('.'); OUT = 'results_v6/analysis/figures_final/supp'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'pdf.fonttype': 42})
INK, INK2, BLUE, ORANGE, RED, YEL = '#0b0b0b', '#52514e', '#2a78d6', '#eb6834', '#e34948', '#ffd400'
W, H = 750, 600; C = 'hand_masks_v2_candidates'
def save(fig, name):
    for e in ('pdf', 'png'): fig.savefig(f'{OUT}/{name}.{e}', dpi=300)
    plt.close(fig); print('saved', f'{OUT}/{name}.pdf')
def img(p): return np.array(Image.open(p).convert('RGB').resize((W, H)))
def clean(ax): ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
CONN = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

def fig_pipeline(n='scene21image1_yes.png', dx=350):
    o = img(f'data/gwi_originals/{n}')
    hand = cv2.imread(f'{C}/tight_hand/{n}', 0) > 0; unit = cv2.imread(f'{C}/tight_unit/{n}', 0) > 0; obj = unit & ~hand
    er = cv2.dilate(hand.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    lm = json.load(open(f'{C}/candidates.json'))[n]
    ys, xs = np.where(unit); cx, cy = xs.mean(), ys.mean(); zx0, zy0 = int(max(0, cx - 125)), int(max(0, cy - 100)); zx1, zy1 = zx0 + 250, zy0 + 200
    FW, FH = 6.875, 2.42
    fig = plt.figure(figsize=(FW, FH))
    def ax_at(r, c, ncol):   # images are 5:4; row 0 = 5 panels, row 1 = 7 panels
        w = FW / ncol; aw = w - .04; ah = aw * .8; y = 1.10 if r == 0 else .04
        return fig.add_axes([(c * w + .02) / FW, y / FH, aw / FW, ah / FH])
    row1 = []
    ax = ax_at(0, 0, 5); ax.imshow(o); ax.add_patch(Rectangle((zx0, zy0), 250, 200, fill=False, ec='white', lw=.8, ls='--')); row1.append((ax, '(a) Original'))
    ax = ax_at(0, 1, 5); ax.imshow(o)
    for h in lm:
        L = np.array(h['landmarks'])
        for a, b in CONN: ax.plot(L[[a, b], 0], L[[a, b], 1], color='#3ee08f', lw=.8)
        ax.plot(L[:, 0], L[:, 1], 'o', ms=1.6, color='white', mec='#3ee08f', mew=.4)
    ax.set_xlim(zx0, zx1); ax.set_ylim(zy1, zy0); row1.append((ax, '(b) MediaPipe landmarks'))
    ax = ax_at(0, 2, 5); ov = o.astype(float).copy(); ov[hand] = .45 * ov[hand] + .55 * np.array([42, 120, 214]); ov[obj] = .45 * ov[obj] + .55 * np.array([235, 104, 52])
    ax.imshow(ov.astype(np.uint8)); ax.set_xlim(zx0, zx1); ax.set_ylim(zy1, zy0); row1.append((ax, '(c) SAM: hand + held object'))
    ax = ax_at(0, 3, 5); ov = o.astype(float).copy(); ov[er] = .35 * ov[er] + .65 * np.array([227, 73, 72]); ax.imshow(ov.astype(np.uint8))
    ax.contour(unit.astype(float), levels=[.5], colors='white', linewidths=.6); ax.set_xlim(zx0, zx1); ax.set_ylim(zy1, zy0); row1.append((ax, '(d) Erase mask (hand + 7 px)'))
    ax = ax_at(0, 4, 5); ax.imshow(img(f'gwi_erasure_v3/erased/{n}')); row1.append((ax, '(e) LaMa: hand erased'))
    for ax, t in row1: clean(ax); ax.set_title(t, fontsize=6.6, color=INK, pad=2)
    g = f'g_dx{dx:+05d}'; P = [('Re-pasted', f'gwi_erasure_v3/repaste/{n}'), ('Background patch', f'gwi_bgpatch/p1/{n}'), (f'Hand moved (+{dx} px)', f'gwi_gradient_h/dx{dx:+05d}/{n}'),
         ('Apple', f'gwi_apple_ctrl/{g}/{n}'), ('Matched apple', f'gwi_apple_matched/{g}/{n}'), ('Gray apple', f'gwi_apple_gray/{g}/{n}'), ('Scrambled apple', f'gwi_apple_scrambled/{g}/{n}')]
    for k, (t, p) in enumerate(P):
        ax = ax_at(1, k, 7); ax.imshow(img(p)); clean(ax); ax.set_title(t, fontsize=6.3, color=INK, pad=2)
        if t == 'Background patch':
            m = np.abs(img(p).astype(int) - img(f'gwi_bgpatch/original/{n}').astype(int)).sum(2) > 0
            ax.contour(m.astype(float), levels=[.5], colors=YEL, linewidths=.6)
    save(fig, 'figS_pipeline')

def fig_readout():
    from scipy.ndimage import gaussian_filter
    sh = pd.read_csv('gwi_shift_v4/shifts.csv'); B = sh[sh.cond == 'original'].set_index('image')
    def dark(hm, k=39):   # ViTGaze/GazeAnywhere DARK (Gaussian blur, then a second-order Taylor step on the log map)
        sys.path.insert(0, 'third_party/ViTGaze/tools'); from utils import dark_inference
        x, y = dark_inference(hm.astype(np.float64).copy(), k); return x, y
    cases = [('Chong', 'chong', 'results_v6/erasure_hm', 'repaste', 'scene25image1_yes.png'), ('GazeAnywhere', 'gazeanywhere', 'results_v6/erasure_hm', 'original', None)]
    # GazeAnywhere example: the original image where DARK and cell centre differ most and one of them changes the hand-box decision
    z = np.load('results_v6/erasure_hm/heatmaps_gazeanywhere_native.npz'); best = None
    for n in B.index:
        hm = np.asarray(z[f'original/{n}'], np.float32); i, j = divmod(int(hm.argmax()), 64); c = ((j + .5) / 64 * W, (i + .5) / 64 * H)
        dx_, dy_ = dark(hm); d = (dx_ / 64 * W, dy_ / 64 * H); b = B.loc[n]; inb = lambda p: b.hand_x1 <= p[0] <= b.hand_x2 and b.hand_y1 <= p[1] <= b.hand_y2
        dist = np.hypot(c[0] - d[0], c[1] - d[1])
        if inb(c) != inb(d) and (best is None or dist > best[0]): best = (dist, n)
    cases[1] = ('GazeAnywhere', 'gazeanywhere', 'results_v6/erasure_hm', 'original', best[1]); print('GazeAnywhere example', best)
    fig, axs = plt.subplots(1, 4, figsize=(6.875, 1.9), gridspec_kw=dict(width_ratios=[1.25, 1, 1.25, 1], wspace=.06))
    for k, (lab, tag, root, cond, n) in enumerate(cases):
        hm = np.asarray((z if tag == 'gazeanywhere' else np.load(f'{root}/heatmaps_{tag}.npz'))[f'{cond}/{n}'], np.float32); b = B.loc[n]
        i, j = divmod(int(hm.argmax()), 64); cw, ch = W / 64, H / 64
        pts = {'cell center (ours)': ((j + .5) * cw, (i + .5) * ch), 'cell corner (eval code)': (j * cw, i * ch), '(i+1)/64 (Sharingan)': ((j + 1) * cw, (i + 1) * ch)}
        dx_, dy_ = dark(hm); pts['DARK (ViTGaze, GazeAnywhere)'] = (dx_ / 64 * W, dy_ / 64 * H)
        sty = {'cell center (ours)': dict(marker='o', color=BLUE, ms=6, mec='white', mew=1), 'cell corner (eval code)': dict(marker='o', mfc='none', mec=RED, ms=6, mew=1.4),
               '(i+1)/64 (Sharingan)': dict(marker='s', mfc='none', mec='#9b59d0', ms=5, mew=1.2), 'DARK (ViTGaze, GazeAnywhere)': dict(marker='D', color='#1baf7a', ms=4.5, mec='white', mew=.7)}
        hmn = (hm - hm.min()) / (np.ptp(hm) + 1e-9); rgba = plt.get_cmap('inferno')(hmn); rgba[..., 3] = .75 * np.clip((hmn - .08) / .6, 0, 1) ** .8
        for q, zoom in ((0, False), (1, True)):
            ax = axs[2 * k + q]; ax.imshow(img(f'gwi_erasure_v3/{cond}/{n}')); ax.imshow(rgba, extent=(0, W, H, 0), interpolation='nearest' if zoom else 'bicubic')
            ax.add_patch(Rectangle((b.hand_x1, b.hand_y1), b.hand_x2 - b.hand_x1, b.hand_y2 - b.hand_y1, fill=False, ec=YEL, lw=1.1))
            for nm, p in pts.items(): ax.plot(*p, ls='', **sty[nm], zorder=5)
            if zoom:
                cx, cy = pts['cell center (ours)']; ax.set_xlim(cx - 45, cx + 45); ax.set_ylim(cy + 36, cy - 36)
                for gx in np.arange(0, W + 1, cw): ax.axvline(gx, color='white', lw=.3, alpha=.6)
                for gy in np.arange(0, H + 1, ch): ax.axhline(gy, color='white', lw=.3, alpha=.6)
                ax.add_patch(Rectangle((j * cw, i * ch), cw, ch, fill=False, ec='white', lw=1.2))
            clean(ax)
        axs[2 * k].set_title(f'{lab}: {n.replace(".png", "")} ({cond.replace("repaste", "re-pasted")})', fontsize=6.3, color=INK, pad=2, loc='left')
        axs[2 * k + 1].set_title('zoom: peak cell (white), 64×64 grid', fontsize=6, color=INK2, pad=2)
    fig.legend([Line2D([], [], ls='', **sty[k]) for k in sty] + [Rectangle((0, 0), 1, 1, fill=False, ec=YEL)], list(sty) + ['hand box'],
               loc='lower center', ncol=5, frameon=False, fontsize=5.8, bbox_to_anchor=(.5, -.02))
    fig.subplots_adjust(left=.005, right=.995, top=.9, bottom=.14); save(fig, 'figS_readout')

GM = ['Gaze-LLE', 'ViTGaze', 'GazeAnywhere', 'Chong', 'Sharingan', 'PAGE ViT-S', 'PAGE ViT-H+', 'PAGE ViT-B']   # Table 1 order
def fig_objects_gradient():
    """object sets (analyze_objects_v6.py): heatmap-share pull vs head distance, hand vs plain apple / mug / phone / plant / square noise."""
    G = pd.read_csv('results_v6/analysis/objects/gradient_objects.csv')
    S = [('hand', BLUE, 'hand (+ held object)'), ('apple', '#1baf7a', 'apple'), ('mug', '#e34948', 'mug'), ('phone', '#9b59d0', 'phone'),
         ('plant', '#8a6d3b', 'plant'), ('noise_square', '#a3a29c', 'square noise')]
    fig, axs = plt.subplots(2, 4, figsize=(6.875, 2.85), sharex=True, sharey=True)
    for ax, m in zip(axs.flat, GM):
        for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
        ax.spines['left'].set_color('#bdbcb6'); ax.spines['bottom'].set_color('#bdbcb6'); ax.tick_params(length=2, color='#bdbcb6', labelsize=6, labelcolor=INK2)
        d = G[G.model == m]
        for it, c, lab in S:
            e = d[d.item == it].sort_values('dist')
            if not len(e): continue
            if it == 'hand': ax.fill_between(e.dist, 100 * e.lo, 100 * e.hi, color=c, alpha=.15, lw=0)
            sig = (e.lo > 0).values
            ax.plot(e.dist, 100 * e.gap, color=c, lw=1.3 if it == 'hand' else 1.0, label=lab)
            ax.plot(e.dist[sig], 100 * e.gap[sig], 'o', color=c, ms=2.4, zorder=3)
            ax.plot(e.dist[~sig], 100 * e.gap[~sig], 'o', mfc='white', mec=c, mew=.7, ms=2.4, zorder=3)
        ax.axhline(0, color='#bdbcb6', lw=.6); ax.axvline(284, color='#8a8984', lw=.5, ls=(0, (3, 2)))
        ax.set_title(m, fontsize=6.8, color=INK, pad=2); ax.set_xlim(200, 700); ax.set_xticks([300, 400, 500, 600])
    for ax in axs[1]: ax.set_xlabel('distance from head (px)', fontsize=6, color=INK2)
    for ax in axs[:, 0]: ax.set_ylabel('pull on heatmap (pp)', fontsize=6, color=INK2)
    h = [Line2D([], [], color=c, lw=1.2, marker='o', ms=3) for _, c, _ in S] + [Line2D([], [], ls='', marker='o', mfc='white', mec=INK2, ms=3)]
    fig.legend(h, [l for _, _, l in S] + ['open marker: 95% CI includes 0'], loc='upper center', ncol=len(h), frameon=False, fontsize=6, bbox_to_anchor=(.5, 1.0), handlelength=1.4, columnspacing=1)
    fig.tight_layout(rect=(0, 0, 1, .93), pad=.3, h_pad=.4, w_pad=.3); save(fig, 'figS_objects_gradient')

def fig_objects_regression():
    """equal-salience regression over all items (analyze_objects_v6.py): coefficient per item vs the reference (scrambled items + noise)."""
    R = pd.read_csv('results_v6/analysis/objects/regression.csv')
    rows = GM + ['Gaze-LLE random (seed 1)', 'Gaze-LLE random (seed 2)', 'Gaze-LLE no-hand (seed 1)', 'Gaze-LLE no-hand (seed 2)']
    T = [('is_hand', 'hand', BLUE), ('is_apple', 'apple', '#1baf7a'), ('is_mug', 'mug', '#e34948'), ('is_phone', 'phone', '#9b59d0'),
         ('is_plant', 'plant', '#8a6d3b'), ('hand_minus_held', 'hand − held objects\n(mug, phone)', INK)]
    fig, axs = plt.subplots(1, len(T), figsize=(6.875, 2.8), sharey=True, gridspec_kw=dict(wspace=.12))
    y = np.arange(len(rows))
    for ax, (term, lab, c) in zip(axs, T):
        r = R[R.term == term].set_index('model').reindex(rows)
        sig = ((r.lo > 0) | (r.hi < 0)).values
        ax.errorbar(100 * r.coef, y, xerr=[100 * (r.coef - r.lo), 100 * (r.hi - r.coef)], fmt='none', ecolor=c, elinewidth=.9, capsize=0)
        ax.plot(100 * r.coef[sig], y[sig], 'o', color=c, ms=3.5, zorder=3); ax.plot(100 * r.coef[~sig], y[~sig], 'o', mfc='white', mec=c, mew=.8, ms=3.5, zorder=3)
        ax.axvline(0, color='#bdbcb6', lw=.7); ax.set_title(lab, fontsize=6.5, color=INK, pad=3)
        ax.axhline(len(GM) - .5, color='#d4d3ce', lw=.6, ls=(0, (2, 2))); ax.axhline(len(GM) + 1.5, color='#d4d3ce', lw=.6, ls=(0, (2, 2)))
        for s_ in ('top', 'right', 'left'): ax.spines[s_].set_visible(False)
        ax.spines['bottom'].set_color('#bdbcb6'); ax.tick_params(length=2, color='#bdbcb6', labelsize=5.8, labelcolor=INK2); ax.tick_params(axis='y', length=0); ax.set_xlim(-20, 40); ax.set_xticks([0, 20])
    axs[0].set_yticks(y); axs[0].set_yticklabels([r.replace('Gaze-LLE no-hand (seed 1)', 'no-hand, run 1').replace('Gaze-LLE no-hand (seed 2)', 'no-hand, run 2').replace('Gaze-LLE random (seed 1)', 'random, run 1').replace('Gaze-LLE random (seed 2)', 'random, run 2') for r in rows], fontsize=6, color=INK); axs[0].invert_yaxis()
    axs[0].tick_params(axis='y', length=0)
    fig.text(.5, .01, 'extra pull over an equally salient scrambled item (percentage points; 95% CI over scenes; open = CI includes 0)', ha='center', fontsize=6, color=INK2)
    fig.subplots_adjust(left=.13, right=.99, top=.86, bottom=.15); save(fig, 'figS_objects_regression')

if __name__ == '__main__':
    for t in sys.argv[1:] or ['pipeline', 'readout', 'objects_gradient', 'objects_regression']: globals()[f'fig_{t}']()
