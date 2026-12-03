"""Object control: an APPLE (no hand) placed wherever the hand(+object) block was placed, on the same hand-and-object-removed
background (shift_preview_v3/images/<img>/removed.png).
  - apple size: its opaque area equals the hand+object block area (tight_unit) of that image; aspect kept
  - apple position: apple's alpha centroid at the hand block's centroid + (dx, dy) of the matching hand condition
  - cutout: swap_objects/apple.png cleaned (largest connected component, holes filled; the raw mask has a grid of specks),
    edge softened like the hand paste (Gaussian sigma 1)
Conditions (folders named like the hand runs, prefixed):
  empty                no hand, no apple (the removed background)
  g_dx<+0000>          every horizontal-gradient position in gwi_gradient_h/positions.csv (g_dx+0000 = apple at the hand's original spot)
  r1_manual_s<k>       round-1 shift positions (gwi_shift_v4/shifts.csv)
  r2_manual_s<k>       round-2 shift positions (gwi_shift_r2/shifts.csv)
Writes gwi_apple_ctrl/<cond>/<image>.png and gwi_apple_ctrl/positions.csv (apple box, overlap with target/head, off-image).
Refuses to overwrite."""
import os, json, numpy as np, cv2, pandas as pd
from PIL import Image
W, H = 750, 600; C = 'hand_masks_v2_candidates'; OUT = 'gwi_apple_ctrl'
if os.path.exists(OUT): raise SystemExit(f'{OUT} exists; refusing to overwrite')
bb = pd.read_csv('annotations/Bounding_boxes_out.csv').set_index('ImageFile'); info = json.load(open(f'{C}/hands_v2.json'))

# clean apple cutout
a = np.array(Image.open('swap_objects/apple.png').convert('RGBA')); m = (a[..., 3] > 127).astype(np.uint8)
n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8); keep = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
ff = keep.copy(); cv2.floodFill(ff, None, (0, 0), 1); keep = keep | (1 - ff)          # fill interior holes
ys, xs = np.where(keep > 0); a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; keep = keep[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
APPLE_RGB, APPLE_M = a[..., :3].astype(np.float32), keep.astype(np.float32); APPLE_AREA = APPLE_M.sum()
print('apple cutout cleaned:', a.shape[:2], 'opaque px', int(APPLE_AREA))

positions = []
pos_g = pd.read_csv('gwi_gradient_h/positions.csv')
for r in pos_g.itertuples(): positions.append((r.image, f'g_dx{r.dx:+05d}', r.dx, 0))
for rnd, f in (('r1', 'gwi_shift_v4/shifts.csv'), ('r2', 'gwi_shift_r2/shifts.csv')):
    s = pd.read_csv(f); s = s[s.cond.str.startswith('manual')]
    for r in s.itertuples(): positions.append((r.image, f'{rnd}_{r.cond}', int(r.dx), int(r.dy)))
P = pd.DataFrame(positions, columns=['image', 'cond', 'dx', 'dy'])

rows = []
for n_, grp in P.groupby('image'):
    b = bb.loc[n_]; base = np.array(Image.open(f'{C}/shift_preview_v3/images/{n_[:-4]}/removed.png').convert('RGB')).astype(np.float32)
    unit = cv2.imread(f'{C}/tight_unit/{n_}', 0) > 0; uy, ux = np.where(unit); hc = np.array([ux.mean(), uy.mean()])
    s = np.sqrt(unit.sum() / APPLE_AREA); aw, ah = max(2, int(round(APPLE_M.shape[1] * s))), max(2, int(round(APPLE_M.shape[0] * s)))
    rgb = cv2.resize(APPLE_RGB, (aw, ah), interpolation=cv2.INTER_AREA); msk = cv2.resize(APPLE_M, (aw, ah), interpolation=cv2.INTER_AREA)
    al = cv2.GaussianBlur((msk > .5).astype(np.float32), (0, 0), 1.0); my, mx = np.where(msk > .5); acen = np.array([mx.mean(), my.mean()])
    tx1, ty1 = b.GazedObj_TopLeftX, b.GazedObj_TopLeftY; tx2, ty2 = tx1 + b.GazedObj_Width, ty1 + b.GazedObj_Height
    hx1, hy1 = b.HeadGaze_TopLeftX, b.HeadGaze_TopLeftY; hx2, hy2 = hx1 + b.HeadGaze_Width, hy1 + b.HeadGaze_Height
    os.makedirs(f'{OUT}/empty', exist_ok=True); Image.fromarray(np.rint(base).astype(np.uint8)).save(f'{OUT}/empty/{n_}')
    for r in grp.itertuples():
        c = hc + [r.dx, r.dy]; x0, y0 = int(round(c[0] - acen[0])), int(round(c[1] - acen[1]))
        a0, a1, b0, b1 = max(0, y0), min(H, y0 + ah), max(0, x0), min(W, x0 + aw)
        out = base.copy()
        if a1 > a0 and b1 > b0:
            q = al[a0 - y0:a1 - y0, b0 - x0:b1 - x0, None]; out[a0:a1, b0:b1] = q * rgb[a0 - y0:a1 - y0, b0 - x0:b1 - x0] + (1 - q) * out[a0:a1, b0:b1]
        os.makedirs(f'{OUT}/{r.cond}', exist_ok=True); Image.fromarray(np.rint(out).astype(np.uint8)).save(f'{OUT}/{r.cond}/{n_}')
        py, px = my + y0, mx + x0; inside = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        rows.append(dict(image=n_, scene=n_.split('image')[0], condition='present' if 'image1' in n_ else 'absent', cond=r.cond, dx=r.dx, dy=r.dy,
                         obj_x1=max(0, int(px.min())), obj_y1=max(0, int(py.min())), obj_x2=min(W, int(px.max()) + 1), obj_y2=min(H, int(py.max()) + 1),
                         off_image=round(1 - inside.mean(), 3), on_target=float(((px >= tx1) & (px <= tx2) & (py >= ty1) & (py <= ty2)).mean()),
                         on_head=float(((px >= hx1) & (px <= hx2) & (py >= hy1) & (py <= hy2)).mean()), obj_cx=c[0], obj_cy=c[1], n_hands=len(info[n_]['hands'])))
d = pd.DataFrame(rows); d.to_csv(f'{OUT}/positions.csv', index=False)
print('images', d.image.nunique(), '| apple images', len(d), '+ 52 empty | by set', d.cond.str.extract(r'^(g|r1|r2)')[0].value_counts().to_dict(),
      '| fully off image', int((d.off_image >= 1).sum()))
