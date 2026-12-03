"""Supplementary figure: the moved hand versus objects of the same area at the same placement, for five gaze models.

Columns: hand moved to the placement; apple (plain); scrambled apple; mug; phone; plant; square white-noise patch.
Rows: Gaze-LLE, ViTGaze, Chong, Sharingan, PAGE ViT-B (as Fig. 2). Points: cell centre of the highest-valued cell.
Definitions as in analyze_objects_v6.py (Fig. 5 / Fig. S3): each item is scored in its own box; pull = heatmap share in the
item's box at the placement minus the share in the same box when the same item sits at the hand's original spot (pp).
Placement: drawn at random (seed 0) among horizontal-gradient placements used by the object analyses (hand and every item off
target and head) within 20 degrees of the head-target line, where pulls occur.
Usage: python make_supp_objects_examples.py [IMAGE DX]
Writes results_v6/analysis/figures_final/supp/figS_objects_examples_<scene>_<dx>.{pdf,png}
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
V6 = {'chong', 'vitgaze', 'sharingan'}
MODELS = [('Gaze-LLE', 'gazelle_baseline'), ('ViTGaze', 'vitgaze'), ('Chong', 'chong'), ('Sharingan', 'sharingan'), ('PAGE ViT-B', 'page_vitb')]
BB = pd.read_csv('annotations/Bounding_boxes_out_v2.csv').set_index('ImageFile')
POS = pd.read_csv('gwi_gradient_h/positions_v2.csv')
ITEMS = ['apple', 'apple_scrambled', 'mug', 'phone', 'plant', 'noise_square']
def pos_file(it):
    if it.startswith('apple'): return 'gwi_apple_ctrl/positions_v2.csv'
    if it == 'noise_square': return 'gwi_noise_square/positions.csv'
    return f'gwi_{it}_ctrl/positions.csv'
def item_boxes(img, cond):
    out = {}
    for it in ITEMS:
        q = pd.read_csv(pos_file(it)); r = q[(q.image == img) & (q.cond == cond)].iloc[0]
        out[it] = ((r.obj_x1, r.obj_y1, r.obj_x2, r.obj_y2), r.on_target, r.on_head)
    return out
def pick(seed=0):
    BBx = BB
    M = POS[(POS.dx != 0) & (POS.on_target == 0) & (POS.on_head == 0)].copy(); ok = []
    for r in M.itertuples():
        try: ib = item_boxes(r.image, f'g_dx{r.dx:+05d}')
        except IndexError: continue
        if any(t > 0 or h > 0 for _, t, h in ib.values()): continue
        b = BBx.loc[r.image]; hc = np.array([b.HeadGaze_TopLeftX + b.HeadGaze_Width / 2, b.HeadGaze_TopLeftY + b.HeadGaze_Height / 2])
        tc = np.array([b.GazedObj_TopLeftX + b.GazedObj_Width / 2, b.GazedObj_TopLeftY + b.GazedObj_Height / 2])
        u = np.array([(r.hand_x1 + r.hand_x2) / 2, (r.hand_y1 + r.hand_y2) / 2]) - hc; v = tc - hc
        if np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))) < 20: ok.append((r.image, r.dx))
    rng = np.random.default_rng(seed); print(len(ok), 'eligible placements'); return ok[rng.integers(len(ok))]


def hm_file(rset, tag):
    v5 = f'results_v5/{rset}/heatmaps_{tag}.npz'
    return v5 if (tag not in V6 and os.path.exists(v5)) else f'results_v6/{rset}/heatmaps_{tag}.npz'


def share(h, box):
    h = np.asarray(h, np.float64); h = h - h.min(); h = h / h.sum(); gh, gw = h.shape; x1, y1, x2, y2 = box
    ys, xs = (np.arange(gh) + .5) / gh * H, (np.arange(gw) + .5) / gw * W
    return 100 * h[((ys[:, None] >= y1) & (ys[:, None] <= y2)) & ((xs[None] >= x1) & (xs[None] <= x2))].sum()


def fig(img, dx):
    mv, ac = f'dx{dx:+05d}', f'g_dx{dx:+05d}'
    r = POS[(POS.image == img) & (POS.dx == dx)].iloc[0]; hbox = (r.hand_x1, r.hand_y1, r.hand_x2, r.hand_y2)
    boxes = {k: v[0] for k, v in item_boxes(img, ac).items()}; boxes['grad_h'] = hbox
    cols = [('Hand', f'gwi_gradient_h/{mv}', 'grad_h', mv), ('Apple', f'gwi_apple_ctrl/{ac}', 'apple', ac),
            ('Scrambled apple', f'gwi_apple_scrambled/{ac}', 'apple_scrambled', ac), ('Mug', f'gwi_mug_ctrl/{ac}', 'mug', ac),
            ('Phone', f'gwi_phone_ctrl/{ac}', 'phone', ac), ('Plant', f'gwi_plant_ctrl/{ac}', 'plant', ac),
            ('Noise patch', f'gwi_noise_square/{ac}', 'noise_square', ac)]
    b = BB.loc[img]; FW = 6.875; cw = (FW - .55) / len(cols); ch = cw * H / W; FH = .2 + len(MODELS) * (ch + .16)
    f = plt.figure(figsize=(FW, FH))
    for i, (mname, tag) in enumerate(MODELS):
        for j, (title, folder, rset, cond) in enumerate(cols):
            z = np.load(hm_file(rset, tag)); box = boxes[rset]
            base = np.asarray(z[('dx+0000' if rset == 'grad_h' else 'g_dx+0000') + f'/{img}'], np.float32)   # same item at the hand's original spot
            ax = f.add_axes([(.55 + j * cw) / FW, (FH - .2 - (i + 1) * (ch + .16) + .02) / FH, (cw - .03) / FW, ch / FH])
            ax.imshow(np.array(Image.open(f'{folder}/{img}').convert('RGB').resize((W, H))))
            h = np.asarray(z[f'{cond}/{img}'], np.float32); hn = (h - h.min()) / (h.max() - h.min() + 1e-9)
            up = np.array(Image.fromarray((hn * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)) / 255.
            ax.imshow(up, cmap='inferno', alpha=.55 * up ** .7)
            gy, gx = divmod(int(h.argmax()), h.shape[1])
            ax.add_patch(Rectangle((b.GazedObj_TopLeftX, b.GazedObj_TopLeftY), b.GazedObj_Width, b.GazedObj_Height, fill=False, ec='white', lw=.6, ls=(0, (3, 2))))
            ax.add_patch(Rectangle(box[:2], box[2] - box[0], box[3] - box[1], fill=False, ec='#ffd400', lw=.6))
            ax.plot((gx + .5) / h.shape[1] * W, (gy + .5) / h.shape[0] * H, 'o', ms=3.2, color='#e5484d', mec='white', mew=.6)
            ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
            ax.set_title(f'{round(share(h, box) - share(base, box)) + 0:+d} pp', fontsize=5.5, pad=1, color='#333')
            if i == 0: ax.text(.5, 1.22, title, transform=ax.transAxes, ha='center', fontsize=6.5, color='#111')
        f.text(.5 / FW, (FH - .2 - (i + 1) * (ch + .16) + .02 + ch / 2) / FH, mname, ha='right', va='center', fontsize=6.5)
    name = f"figS_objects_examples_{img.split('image')[0]}_{dx:+d}"
    f.savefig(f'{OUT}/{name}.pdf'); f.savefig(f'{OUT}/{name}.png', dpi=200); plt.close(f); print('saved', name)


if __name__ == '__main__':
    a = sys.argv[1:]
    img, dx = (a[0], int(a[1])) if a else pick(); print('placement', img, dx); fig(img, dx)
