"""Horizontal gradient: for every GWI image, slide the hand(+held object) block horizontally in 50 px steps across the image
(dy = 0), keeping >= 75% of the block inside the image. Positions MAY overlap the target and head (that's the point).
Same paste as make_shift_v4.py / build_shift_preview_v3.py (tight_unit soft alpha over shift_preview_v3 removed.png).
Output: gwi_gradient_h/dx<+0000>/<image>.png (dx = 0 is the re-pasted control, also copied to repaste_unit/),
gwi_gradient_h/positions.csv with hand box, hand-pixel overlap with target/head boxes, and distances. Refuses to overwrite."""
import os, json, numpy as np, cv2, pandas as pd
from PIL import Image
W, H = 750, 600; STEP = 50; KEEP = .75
C = 'hand_masks_v2_candidates'; ORIG = 'data/gwi_originals'; OUT = 'gwi_gradient_h'
if os.path.exists(OUT): raise SystemExit(f'{OUT} exists; refusing to overwrite')
bb = pd.read_csv('annotations/Bounding_boxes_out.csv').set_index('ImageFile'); info = json.load(open(f'{C}/hands_v2.json'))
rows = []
for n in sorted(info):
    b = bb.loc[n]; o = np.array(Image.open(f'{ORIG}/{n}').convert('RGB').resize((W, H)))
    base = np.array(Image.open(f'{C}/shift_preview_v3/images/{n[:-4]}/removed.png').convert('RGB'))
    unit = cv2.imread(f'{C}/tight_unit/{n}', 0) > 0; ys, xs = np.where(unit)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1; hc = np.array([xs.mean(), ys.mean()])
    al = cv2.GaussianBlur(unit.astype(np.float32), (0, 0), 1.0); al[~(cv2.dilate(unit.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)] = 0
    pad = 4; X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad); pa = al[Y0:Y1, X0:X1, None]; pr = o[Y0:Y1, X0:X1]
    tx1, ty1 = b.GazedObj_TopLeftX, b.GazedObj_TopLeftY; tx2, ty2 = tx1 + b.GazedObj_Width, ty1 + b.GazedObj_Height
    hx1, hy1 = b.HeadGaze_TopLeftX, b.HeadGaze_TopLeftY; hx2, hy2 = hx1 + b.HeadGaze_Width, hy1 + b.HeadGaze_Height
    tc, headc = np.array([(tx1 + tx2) / 2, (ty1 + ty2) / 2]), np.array([(hx1 + hx2) / 2, (hy1 + hy2) / 2])
    for dx in range(-W, W + 1, STEP):
        xx = xs + dx; inside = (xx >= 0) & (xx < W)
        if inside.mean() < KEEP: continue
        out = base.astype(np.float32).copy(); xs_ = X0 + dx; x2 = xs_ + pa.shape[1]; b0, b1 = max(0, xs_), min(W, x2)
        q = pa[:, b0 - xs_:b1 - xs_]; out[Y0:Y1, b0:b1] = q * pr[:, b0 - xs_:b1 - xs_] + (1 - q) * out[Y0:Y1, b0:b1]
        img = np.rint(out).astype(np.uint8)
        for cond in ([f'dx{dx:+05d}', 'repaste_unit'] if dx == 0 else [f'dx{dx:+05d}']):
            os.makedirs(f'{OUT}/{cond}', exist_ok=True); Image.fromarray(img).save(f'{OUT}/{cond}/{n}')
        c = hc + [dx, 0]
        rows.append(dict(image=n, scene=n.split('image')[0], condition='present' if 'image1' in n else 'absent', cond=f'dx{dx:+05d}', dx=dx,
                         hand_x1=max(0, x0 + dx), hand_y1=y0, hand_x2=min(W, x1 + dx), hand_y2=y1, off_image=round(1 - inside.mean(), 3),
                         on_target=float(((xx >= tx1) & (xx <= tx2) & (ys >= ty1) & (ys <= ty2)).mean()),
                         on_head=float(((xx >= hx1) & (xx <= hx2) & (ys >= hy1) & (ys <= hy2)).mean()),
                         hand_cx=c[0], target_cx=tc[0], head_cx=headc[0], head_dist=float(np.linalg.norm(c - headc)), target_dist=float(np.linalg.norm(c - tc))))
d = pd.DataFrame(rows); d.to_csv(f'{OUT}/positions.csv', index=False)
print('images', d.image.nunique(), '| positions', len(d), '| per image median', int(d.groupby('image').size().median()),
      '| positions with hand on target', int((d.on_target > 0).sum()), '| on head', int((d.on_head > 0).sum()))
