"""Object-swap controls for more objects, built EXACTLY like the apple sets (make_apple_ctrl.py + make_apple_variants.py),
at the same positions as gwi_apple_ctrl (every horizontal-gradient position + round-1/round-2 manual shifts), on the same
hand-and-object-removed background (hand_masks_v2_candidates/shift_preview_v3/images/<img>/removed.png).

Usage:  python make_object_ctrl.py <obj> [--out-prefix gwi] [--limit N]
  obj in {mug, plant, phone}  -> gwi_<obj>_ctrl/      plain cut-out (as gwi_apple_ctrl)
                                 gwi_<obj>_matched/   L* (CIELAB lightness) mean/std set to the hand's (tight_hand on the
                                                      original photo); a*/b* kept                  (as gwi_apple_matched)
                                 gwi_<obj>_gray/      matched, colour removed (a* = b* = 0)        (as gwi_apple_gray)
                                 gwi_<obj>_scrambled/ phase-scrambled inside the outline, then L*-matched (as gwi_apple_scrambled)
  obj == noise                -> gwi_noise_square/    ONE shared set: a SQUARE of achromatic Gaussian white noise (the user's
                                                      original noise manipulation, make_noise_floor.py), L*-matched to the hand
                                                      like the variants; side = sqrt(area of the hand + held object block), so
                                                      its area equals the block's; centred where the objects' alpha centroid goes.
  obj == apple                -> reproduces the apple sets (validation only; use --out-prefix to write elsewhere)

Shared with the apple sets: object area = hand+object block area (tight_unit) of that image, aspect kept; the object's alpha
centroid at the block centroid + (dx, dy) of the matching hand condition; edge softened with a Gaussian (sigma 1).
Random seeds are fixed per image (the same scramble / noise pattern at every position of that image):
apple: 1000 + image index (as make_apple_variants.py); others: crc32('<obj>|<image>').
Cut-outs are cleaned by object_cutouts.py (mug: checkerboard in the handle removed; phone: shadow ledge removed).
Target / head overlap flags use annotations/Bounding_boxes_out_v2.csv (scenes 1/6 corrected).
No 'empty' folder: reuse gwi_apple_ctrl/empty (the same removed background). Refuses to overwrite.
"""
import os, sys, zlib, argparse, numpy as np, cv2, pandas as pd
from PIL import Image
from object_cutouts import load_cutout

ap = argparse.ArgumentParser(); ap.add_argument('obj'); ap.add_argument('--out-prefix', default='gwi'); ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args(); OBJ = args.obj
W, H = 750, 600; C = 'hand_masks_v2_candidates'; ORIG = 'data/gwi_originals'
VARS = ('noise_square',) if OBJ == 'noise' else ('ctrl', 'matched', 'gray', 'scrambled')
OUTS = {v: f'{args.out_prefix}_{v}' if OBJ == 'noise' else f'{args.out_prefix}_{OBJ}_{v}' for v in VARS}
for o in OUTS.values():
    if os.path.exists(o): raise SystemExit(f'{o} exists; refusing to overwrite')
bb = pd.read_csv('annotations/Bounding_boxes_out_v2.csv').set_index('ImageFile')


def match_L(rgb, mask, tm, ts):                                   # = make_apple_variants.match_L
    lab = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32); L = lab[..., 0]
    cm, cs = L[mask].mean(), L[mask].std() + 1e-6
    L[mask] = np.clip((L[mask] - cm) / cs * ts + tm, 0, 255); lab[..., 0] = L
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
def phase_scramble(rgb, rng):                                     # = make_apple_variants.phase_scramble
    h, w = rgb.shape[:2]; rp = np.angle(np.fft.fft2(rng.random((h, w)))); out = np.zeros((h, w, 3), np.float32)
    for c in range(3):
        out[..., c] = np.real(np.fft.ifft2(np.abs(np.fft.fft2(rgb[..., c].astype(np.float32))) * np.exp(1j * rp)))
    return np.clip(out, 0, 255).astype(np.uint8)


if OBJ == 'noise': CUT_M = np.ones((100, 100), np.float32); CUT_RGB = None      # square; aspect 1
else: CUT_RGB, CUT_M = load_cutout(OBJ)
CUT_AREA = CUT_M.sum()

# positions: identical construction to make_apple_ctrl.py, checked against gwi_apple_ctrl/positions.csv
positions = []
for r in pd.read_csv('gwi_gradient_h/positions.csv').itertuples(): positions.append((r.image, f'g_dx{r.dx:+05d}', r.dx, 0))
for rnd, f in (('r1', 'gwi_shift_v4/shifts.csv'), ('r2', 'gwi_shift_r2/shifts.csv')):
    s = pd.read_csv(f); s = s[s.cond.str.startswith('manual')]
    for r in s.itertuples(): positions.append((r.image, f'{rnd}_{r.cond}', int(r.dx), int(r.dy)))
P = pd.DataFrame(positions, columns=['image', 'cond', 'dx', 'dy'])
A = pd.read_csv('gwi_apple_ctrl/positions.csv')[['image', 'cond', 'dx', 'dy']]
assert P.sort_values(['image', 'cond']).reset_index(drop=True).equals(A.sort_values(['image', 'cond']).reset_index(drop=True)), 'positions differ from the apple set'

rows, stats = [], []
for img_i, (n_, grp) in enumerate(P.groupby('image')):
    if args.limit and img_i >= args.limit: break
    b = bb.loc[n_]
    base = np.array(Image.open(f'{C}/shift_preview_v3/images/{n_[:-4]}/removed.png').convert('RGB')).astype(np.float32)
    o = np.array(Image.open(f'{ORIG}/{n_}').convert('RGB').resize((W, H)))
    unit = cv2.imread(f'{C}/tight_unit/{n_}', 0) > 0; hand = cv2.imread(f'{C}/tight_hand/{n_}', 0) > 0
    Lh = cv2.cvtColor(o, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)[hand]; tm, ts = Lh.mean(), Lh.std()
    uy, ux = np.where(unit); hc = np.array([ux.mean(), uy.mean()])
    s = np.sqrt(unit.sum() / CUT_AREA); aw, ah = max(2, int(round(CUT_M.shape[1] * s))), max(2, int(round(CUT_M.shape[0] * s)))
    msk = cv2.resize(CUT_M, (aw, ah), interpolation=cv2.INTER_AREA) > .5
    al = cv2.GaussianBlur(msk.astype(np.float32), (0, 0), 1.0); my, mx = np.where(msk); acen = np.array([mx.mean(), my.mean()])
    seed = 1000 + img_i if OBJ == 'apple' else zlib.crc32(f'{OBJ}|{n_}'.encode())
    if OBJ == 'noise':
        nz = np.random.default_rng(seed).normal(127, 40, (ah, aw)).clip(0, 255).astype(np.uint8)
        v_rgb = {'noise_square': match_L(np.dstack([nz] * 3), msk, tm, ts)}
    else:
        rgb = cv2.resize(CUT_RGB, (aw, ah), interpolation=cv2.INTER_AREA)
        fill = rgb.copy(); fill[~msk] = rgb[msk].mean(0)
        v_rgb = {'ctrl': np.clip(rgb, 0, 255), 'matched': match_L(rgb, msk, tm, ts)}
        v_rgb['scrambled'] = match_L(phase_scramble(fill, np.random.default_rng(seed)), msk, tm, ts)
        g = cv2.cvtColor(v_rgb['matched'], cv2.COLOR_RGB2LAB); g[..., 1:] = 128; v_rgb['gray'] = cv2.cvtColor(g, cv2.COLOR_LAB2RGB)
    for v, vr in v_rgb.items():
        lab_v = cv2.cvtColor(np.rint(vr).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        stats.append(dict(image=n_, obj=OBJ, variant=v, obj_w=aw, obj_h=ah, obj_area=int(msk.sum()), unit_area=int(unit.sum()),
                          hand_L_mean=tm, hand_L_std=ts, obj_L_mean=lab_v[..., 0][msk].mean(), obj_L_std=lab_v[..., 0][msk].std(),
                          obj_chroma=float(np.hypot(lab_v[..., 1][msk] - 128, lab_v[..., 2][msk] - 128).mean())))
        vr = vr.astype(np.float32) if v != 'ctrl' else vr
        for r in grp.itertuples():
            c = hc + [r.dx, r.dy]; x0, y0 = int(round(c[0] - acen[0])), int(round(c[1] - acen[1]))
            a0, a1, b0, b1 = max(0, y0), min(H, y0 + ah), max(0, x0), min(W, x0 + aw); out = base.copy()
            if a1 > a0 and b1 > b0:
                q = al[a0 - y0:a1 - y0, b0 - x0:b1 - x0, None]; out[a0:a1, b0:b1] = q * vr[a0 - y0:a1 - y0, b0 - x0:b1 - x0] + (1 - q) * out[a0:a1, b0:b1]
            os.makedirs(f'{OUTS[v]}/{r.cond}', exist_ok=True); Image.fromarray(np.rint(out).astype(np.uint8)).save(f'{OUTS[v]}/{r.cond}/{n_}')
    tx1, ty1 = b.GazedObj_TopLeftX, b.GazedObj_TopLeftY; tx2, ty2 = tx1 + b.GazedObj_Width, ty1 + b.GazedObj_Height
    hx1, hy1 = b.HeadGaze_TopLeftX, b.HeadGaze_TopLeftY; hx2, hy2 = hx1 + b.HeadGaze_Width, hy1 + b.HeadGaze_Height
    for r in grp.itertuples():
        c = hc + [r.dx, r.dy]; x0, y0 = int(round(c[0] - acen[0])), int(round(c[1] - acen[1]))
        py, px = my + y0, mx + x0; inside = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        rows.append(dict(image=n_, scene=n_.split('image')[0], condition='present' if 'image1' in n_ else 'absent', cond=r.cond, dx=r.dx, dy=r.dy,
                         obj_x1=max(0, int(px.min())), obj_y1=max(0, int(py.min())), obj_x2=min(W, int(px.max()) + 1), obj_y2=min(H, int(py.max()) + 1),
                         off_image=round(1 - inside.mean(), 3), on_target=float(((px >= tx1) & (px <= tx2) & (py >= ty1) & (py <= ty2)).mean()),
                         on_head=float(((px >= hx1) & (px <= hx2) & (py >= hy1) & (py <= hy2)).mean()), obj_cx=c[0], obj_cy=c[1]))
    print('done', n_, flush=True)

d = pd.DataFrame(rows); S = pd.DataFrame(stats)
for v, o in OUTS.items():
    d.to_csv(f'{o}/positions.csv', index=False); S[S.variant == v].to_csv(f'{o}/variant_stats.csv', index=False)
print(OBJ, '| images', d.image.nunique(), '| placements per set', len(d), '| sets', list(OUTS.values()), '| fully off image', int((d.off_image >= 1).sum()),
      '| any target overlap', int((d.on_target > 0).sum()))
print('L* match |obj - hand| (mean, std):', S.groupby('variant').apply(lambda x: f"{(x.obj_L_mean - x.hand_L_mean).abs().mean():.1f}, {(x.obj_L_std - x.hand_L_std).abs().mean():.1f}").to_dict())
