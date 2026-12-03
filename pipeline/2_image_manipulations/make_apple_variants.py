"""Apple variants for the salience control, at EXACTLY the positions of gwi_apple_ctrl (same size, same placement):
  matched    apple with its L* (CIELAB lightness) mean/std set to the HAND's L* mean/std in that image (hand pixels = tight_hand
             mask on the original photo); a*/b* (colour) kept  -> brightness/contrast-matched apple
  scrambled  phase-scrambled apple (amplitude spectrum kept, phase randomised; one fixed seed per image, so the same pattern at
             every position), then L*-matched to the hand like 'matched', cut to the apple silhouette -> salient, not an object
  gray       'matched' apple with colour removed (a* = b* = 0) -> same lightness/contrast as the hand, no colour
match_L and phase_scramble are the functions from generate_gwi_v2.py / make_scramble_controls.py. Before scrambling, pixels
outside the apple are filled with the apple's mean colour so the silhouette edge doesn't dominate the spectrum.
Output: gwi_apple_<variant>/<cond>/<image>.png with the same cond names as gwi_apple_ctrl (no 'empty'; reuse gwi_apple_ctrl/empty).
Refuses to overwrite."""
import os, json, numpy as np, cv2, pandas as pd
from PIL import Image
W, H = 750, 600; C = 'hand_masks_v2_candidates'; ORIG = 'data/gwi_originals'
VARS = ('matched', 'scrambled', 'gray')
for v in VARS:
    if os.path.exists(f'gwi_apple_{v}'): raise SystemExit(f'gwi_apple_{v} exists; refusing to overwrite')

def match_L(rgb, mask, tm, ts):
    lab = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32); L = lab[..., 0]
    cm, cs = L[mask].mean(), L[mask].std() + 1e-6
    L[mask] = np.clip((L[mask] - cm) / cs * ts + tm, 0, 255); lab[..., 0] = L
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
def phase_scramble(rgb, rng):
    h, w = rgb.shape[:2]; rp = np.angle(np.fft.fft2(rng.random((h, w)))); out = np.zeros((h, w, 3), np.float32)
    for c in range(3):
        out[..., c] = np.real(np.fft.ifft2(np.abs(np.fft.fft2(rgb[..., c].astype(np.float32))) * np.exp(1j * rp)))
    return np.clip(out, 0, 255).astype(np.uint8)

# same cleaned apple cutout as make_apple_ctrl.py
a = np.array(Image.open('swap_objects/apple.png').convert('RGBA')); m = (a[..., 3] > 127).astype(np.uint8)
n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8); keep = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
ff = keep.copy(); cv2.floodFill(ff, None, (0, 0), 1); keep = keep | (1 - ff)
ys, xs = np.where(keep > 0); a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; keep = keep[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
APPLE_RGB, APPLE_M = a[..., :3].astype(np.float32), keep.astype(np.float32); APPLE_AREA = APPLE_M.sum()

P = pd.read_csv('gwi_apple_ctrl/positions.csv'); stats = []
for img_i, (n_, grp) in enumerate(P.groupby('image')):
    base = np.array(Image.open(f'{C}/shift_preview_v3/images/{n_[:-4]}/removed.png').convert('RGB')).astype(np.float32)
    o = np.array(Image.open(f'{ORIG}/{n_}').convert('RGB').resize((W, H)))
    unit = cv2.imread(f'{C}/tight_unit/{n_}', 0) > 0; hand = cv2.imread(f'{C}/tight_hand/{n_}', 0) > 0
    Lh = cv2.cvtColor(o, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)[hand]; tm, ts = Lh.mean(), Lh.std()
    uy, ux = np.where(unit); hc = np.array([ux.mean(), uy.mean()])
    s = np.sqrt(unit.sum() / APPLE_AREA); aw, ah = max(2, int(round(APPLE_M.shape[1] * s))), max(2, int(round(APPLE_M.shape[0] * s)))
    rgb = cv2.resize(APPLE_RGB, (aw, ah), interpolation=cv2.INTER_AREA); msk = cv2.resize(APPLE_M, (aw, ah), interpolation=cv2.INTER_AREA) > .5
    al = cv2.GaussianBlur(msk.astype(np.float32), (0, 0), 1.0); my, mx = np.where(msk); acen = np.array([mx.mean(), my.mean()])
    fill = rgb.copy(); fill[~msk] = rgb[msk].mean(0)
    v_rgb = {'matched': match_L(rgb, msk, tm, ts)}
    v_rgb['scrambled'] = match_L(phase_scramble(fill, np.random.default_rng(1000 + img_i)), msk, tm, ts)
    g = cv2.cvtColor(v_rgb['matched'], cv2.COLOR_RGB2LAB); g[..., 1:] = 128; v_rgb['gray'] = cv2.cvtColor(g, cv2.COLOR_LAB2RGB)
    for v, vr in v_rgb.items():
        Lv = cv2.cvtColor(vr, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)[msk]
        stats.append(dict(image=n_, variant=v, hand_L_mean=tm, hand_L_std=ts, obj_L_mean=Lv.mean(), obj_L_std=Lv.std()))
        vr = vr.astype(np.float32)
        for r in grp.itertuples():
            c = hc + [r.dx, r.dy]; x0, y0 = int(round(c[0] - acen[0])), int(round(c[1] - acen[1]))
            a0, a1, b0, b1 = max(0, y0), min(H, y0 + ah), max(0, x0), min(W, x0 + aw); out = base.copy()
            if a1 > a0 and b1 > b0:
                q = al[a0 - y0:a1 - y0, b0 - x0:b1 - x0, None]; out[a0:a1, b0:b1] = q * vr[a0 - y0:a1 - y0, b0 - x0:b1 - x0] + (1 - q) * out[a0:a1, b0:b1]
            os.makedirs(f'gwi_apple_{v}/{r.cond}', exist_ok=True); Image.fromarray(np.rint(out).astype(np.uint8)).save(f'gwi_apple_{v}/{r.cond}/{n_}')
S = pd.DataFrame(stats); S.to_csv('gwi_apple_matched/variant_stats.csv', index=False)
print('images per variant', len(P), '| L* match check (|obj - hand| mean, std):',
      S.groupby('variant').apply(lambda d: f"{(d.obj_L_mean - d.hand_L_mean).abs().mean():.1f}, {(d.obj_L_std - d.hand_L_std).abs().mean():.1f}").to_dict())
