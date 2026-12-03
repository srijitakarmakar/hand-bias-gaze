"""Supplementary figure: the prediction tracks the hand as it moves into the scene, on several GWI scenes.

Rows: photographs drawn at random (seed 0; 3 object-in-hand, 3 empty-hand) among the 52 GWI photographs with at least 4 valid horizontal-gradient
placements toward the target side (placement keeps >=75% of the hand in the image and does not touch target or head;
corrected v2 targets). Columns: the original position (dx=0) and 4 placements evenly spaced over the valid ones toward
the target. Each panel: one model's heatmap, its predicted point (cell center of the highest-valued cell), the moved hand
box (yellow) and the target (dashed). Label: hand-to-head distance (px) and the pull: heatmap share in the hand box minus the share in the same box in the unmoved photograph (pp), as in Fig. 4.
Usage: python make_supp_tracking.py [model_tag ...]   (default: gazelle_baseline page_vitb)
Writes results_v6/analysis/figures_final/supp/figS_tracking_<tag>.{pdf,png}
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

os.chdir('.')
OUT = 'results_v6/analysis/figures_final/supp'; os.makedirs(OUT, exist_ok=True)
W, H = 750, 600
NAMES = {'gazelle_baseline': 'Gaze-LLE', 'page_vitb': 'PAGE ViT-B', 'vitgaze': 'ViTGaze', 'chong': 'Chong',
         'sharingan': 'Sharingan', 'gazeanywhere_native': 'GazeAnywhere', 'page_vits': 'PAGE ViT-S', 'page_vithplus': 'PAGE ViT-H+'}
V6 = {'chong', 'vitgaze', 'sharingan', 'gazeanywhere_native'}
BB = pd.read_csv('annotations/Bounding_boxes_out_v2.csv').set_index('ImageFile')
POS = pd.read_csv('gwi_gradient_h/positions_v2.csv')
N_ROWS, N_COLS, SEED = 6, 5, 0


def pick():
    rows = []
    for img, d in POS.groupby('image'):
        toward = np.sign(d.target_cx.iloc[0] - d.head_cx.iloc[0])
        ok = d[(d.dx * toward > 0) & (d.on_target == 0) & (d.on_head == 0) & (d.off_image.fillna(0) == 0)].copy()
        ok['step'] = ok.dx * toward; ok = ok.sort_values('step')
        if len(ok) < N_COLS - 1: continue
        idx = np.round(np.linspace(0, len(ok) - 1, N_COLS - 1)).astype(int)
        rows.append((img, [d[d.dx == 0].iloc[0]] + [ok.iloc[i] for i in idx]))
    rng = np.random.default_rng(SEED); sel = []
    for tag in ('image1_yes', 'image2_no'):   # half object-in-hand, half empty-hand photographs
        cand = [i for i, r in enumerate(rows) if tag in r[0]]; sel += list(rng.choice(cand, N_ROWS // 2, replace=False))
    return [rows[i] for i in sel], len(rows)


def share(h, box):
    h = np.asarray(h, np.float64); h = h - h.min(); h = h / h.sum()
    gh, gw = h.shape; x1, y1, x2, y2 = box
    ys, xs = (np.arange(gh) + .5) / gh * H, (np.arange(gw) + .5) / gw * W
    m = (ys[:, None] >= y1) & (ys[:, None] <= y2) & (xs[None] >= x1) & (xs[None] <= x2)
    return 100 * h[m].sum()


def fig(tag):
    sel, n_elig = pick()
    z = np.load(f"{'results_v6' if tag in V6 else 'results_v5'}/grad_h/heatmaps_{tag}.npz")
    FW = 6.875; cw = FW / N_COLS; ch = cw * H / W; FH = N_ROWS * (ch + .16) + .25
    f = plt.figure(figsize=(FW, FH))
    for i, (img, cols) in enumerate(sel):
        b = BB.loc[img]
        for j, r in enumerate(cols):
            ax = f.add_axes([(j * cw + .02) / FW, (FH - .25 - (i + 1) * (ch + .16) + .02) / FH, (cw - .04) / FW, ch / FH])
            ax.imshow(np.array(Image.open(f'gwi_gradient_h/{r.cond}/{img}').convert('RGB').resize((W, H))))
            h = np.asarray(z[f'{r.cond}/{img}'], np.float32); hn = (h - h.min()) / (h.max() - h.min() + 1e-9)
            ax.imshow(np.array(Image.fromarray((hn * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)) / 255.,
                      cmap='inferno', alpha=.55 * (np.array(Image.fromarray((hn * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)) / 255.) ** .7)
            gy, gx = divmod(int(h.argmax()), h.shape[1]); px, py = (gx + .5) / h.shape[1] * W, (gy + .5) / h.shape[0] * H
            hb = (r.hand_x1, r.hand_y1, r.hand_x2, r.hand_y2)
            ax.add_patch(Rectangle((hb[0], hb[1]), hb[2] - hb[0], hb[3] - hb[1], fill=False, ec='#ffd400', lw=.8))
            ax.add_patch(Rectangle((b.GazedObj_TopLeftX, b.GazedObj_TopLeftY), b.GazedObj_Width, b.GazedObj_Height, fill=False, ec='white', lw=.7, ls=(0, (3, 2))))
            ax.plot(px, py, 'o', ms=3.5, color='#e5484d', mec='white', mew=.6)
            ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
            # pull = heatmap share in the moved hand's box minus the share in the same box in the unmoved photograph (as in Fig. 4)
            pull = round(share(h, hb) - share(np.asarray(z[f'dx+0000/{img}'], np.float32), hb)) + 0
            lab = f'original, {r.head_dist:.0f} px' if j == 0 else f'{r.head_dist:.0f} px · pull {pull:+.0f} pp'
            ax.set_title(lab, fontsize=5.6, pad=1.5, color='#222')
    f.suptitle(NAMES.get(tag, tag), x=.5, y=1 - .02 / FH, fontsize=7.5, fontweight='bold', va='top')
    f.savefig(f'{OUT}/figS_tracking_{tag}.pdf'); f.savefig(f'{OUT}/figS_tracking_{tag}.png', dpi=200); plt.close(f)
    print(f'saved figS_tracking_{tag}; eligible photographs {n_elig}; shown', [s[0] for s in sel])


if __name__ == '__main__':
    for t in sys.argv[1:] or ['gazelle_baseline', 'page_vitb']: fig(t)
