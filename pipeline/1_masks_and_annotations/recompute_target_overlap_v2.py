"""recompute pixel-level on_target with the corrected annotations (annotations/Bounding_boxes_out_v2.csv;
scenes 1/6 target <-> non-gazed swapped). Same pixel logic as the generators: moved hand = hand_masks_v2_candidates/tight_unit
shifted by (dx, dy) (make_gradient_h.py; rounds 1/2 use the same unit); apple = cleaned apple cut-out scaled to the unit's area
(make_apple_ctrl.py). First reproduces the OLD flags with the OLD boxes (check), then writes new files next to the old ones:
  gwi_gradient_h/positions_v2.csv, gwi_apple_ctrl/positions_v2.csv, gwi_shift_{v4,r2}/target_overlap_v2.csv (on_target replaced)."""
import numpy as np, pandas as pd, cv2
from PIL import Image
W, H = 750, 600; C = 'hand_masks_v2_candidates'
OLD = pd.read_csv('annotations/Bounding_boxes_out.csv').set_index('ImageFile')
NEW = pd.read_csv('annotations/Bounding_boxes_out_v2.csv').set_index('ImageFile')
def tbox(bb, n): b = bb.loc[n]; return b.GazedObj_TopLeftX, b.GazedObj_TopLeftY, b.GazedObj_TopLeftX + b.GazedObj_Width, b.GazedObj_TopLeftY + b.GazedObj_Height
def frac(px, py, t): return float(((px >= t[0]) & (px <= t[2]) & (py >= t[1]) & (py <= t[3])).mean())
U = {}
def unit(n):
    if n not in U: u = cv2.imread(f'{C}/tight_unit/{n}', 0) > 0; ys, xs = np.where(u); U[n] = (xs, ys)
    return U[n]
# apple cut-out exactly as make_apple_ctrl.py
a = np.array(Image.open('swap_objects/apple.png').convert('RGBA')); m = (a[..., 3] > 127).astype(np.uint8)
_, lab, st, _ = cv2.connectedComponentsWithStats(m, 8); keep = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
ff = keep.copy(); cv2.floodFill(ff, None, (0, 0), 1); keep = keep | (1 - ff)
ys, xs = np.where(keep > 0); keep = keep[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; AM = keep.astype(np.float32); AA = AM.sum()
def apple_px(n, dx, dy):
    xs, ys = unit(n); hc = np.array([xs.mean(), ys.mean()]); s = np.sqrt(len(xs) / AA)
    aw, ah = max(2, int(round(AM.shape[1] * s))), max(2, int(round(AM.shape[0] * s)))
    msk = cv2.resize(AM, (aw, ah), interpolation=cv2.INTER_AREA); my, mx = np.where(msk > .5); acen = np.array([mx.mean(), my.mean()])
    c = hc + [dx, dy]; x0, y0 = int(round(c[0] - acen[0])), int(round(c[1] - acen[1])); return mx + x0, my + y0
def hand_px(n, dx, dy): xs, ys = unit(n); return xs + dx, ys + dy
rep = []
def redo(df, pxf, dxdy, name):
    old = np.array([frac(*pxf(r.image, *dxdy(r)), tbox(OLD, r.image)) for r in df.itertuples()])
    new = np.array([frac(*pxf(r.image, *dxdy(r)), tbox(NEW, r.image)) for r in df.itertuples()])
    ok = np.isclose(old, df.on_target.values, atol=1e-6); s16 = df.image.str.match(r'scene(1|6)image').values
    rep.append(f'{name}: {len(df)} rows; old flags reproduced {ok.sum()}/{len(df)}; changed with v2 boxes: {int(((old > 0) != (new > 0)).sum())} '
               f'(newly on target {int(((old == 0) & (new > 0)).sum())}, no longer {int(((old > 0) & (new == 0)).sum())}); changes outside scenes 1/6: {int(((old != new) & ~s16).sum())}')
    out = df.copy(); out['on_target_v1'] = df.on_target; out['on_target'] = new; return out, ok.all()
g = pd.read_csv('gwi_gradient_h/positions.csv'); g2, ok1 = redo(g, hand_px, lambda r: (r.dx, 0), 'gradient (hand)')
ap = pd.read_csv('gwi_apple_ctrl/positions.csv'); ap2, ok2 = redo(ap, apple_px, lambda r: (r.dx, r.dy), 'apple positions')
outs = {}
for f in ('gwi_shift_v4', 'gwi_shift_r2'):
    t = pd.read_csv(f'{f}/target_overlap.csv'); s = pd.read_csv(f'{f}/shifts.csv')[['cond', 'image', 'dx', 'dy']]
    t = t.merge(s, on=['cond', 'image'], how='left'); outs[f] = redo(t, hand_px, lambda r: (r.dx, r.dy), f)
print('\n'.join(rep))
if ok1 and ok2 and all(v[1] for v in outs.values()):
    g2.to_csv('gwi_gradient_h/positions_v2.csv', index=False); ap2.to_csv('gwi_apple_ctrl/positions_v2.csv', index=False)
    for f, (d, _) in outs.items(): d.drop(columns=['dx', 'dy']).to_csv(f'{f}/target_overlap_v2.csv', index=False)
    open('annotations/target_overlap_v2_REPORT.txt', 'w').write('\n'.join(rep) + '\n'); print('written')
else: print('NOT written: old flags not reproduced exactly')
