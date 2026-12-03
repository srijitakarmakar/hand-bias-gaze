"""Bottom-up salience of every pasted item (hand, apple, apple_matched, apple_scrambled, apple_gray) at every position in every
scene image. Item pixels = pixels differing from the empty background (gwi_apple_ctrl/empty, the hand-and-object-removed image)
inside the item's box (+4 px); for the hand at its original spot we use the re-pasted image (dx+0000), not the raw photo.
Measures:
  sal_rel     mean spectral-residual saliency (OpenCV StaticSaliencySpectralResidual) inside the item / image mean
  sal_box     same, over the item's bounding box
  dE_ring     CIELAB colour difference between item mean and its surround ring (3-15 px outside the item)
  dL_ring     |L* item mean - L* ring mean|;  L_std  L* standard deviation inside the item (internal contrast)
  area_px     item pixel count
Writes results_v5/salience/salience.csv"""
import os, numpy as np, cv2, pandas as pd
from multiprocessing import Pool
from PIL import Image
W, H = 750, 600; OUT = 'results_v5/salience'; os.makedirs(OUT, exist_ok=True)

def items():
    rows = []
    g = pd.read_csv('gwi_gradient_h/positions.csv')
    for r in g.itertuples(): rows.append(('hand', 'grad', r.cond, f'gwi_gradient_h/{r.cond}/{r.image}', r.image, r.hand_x1, r.hand_y1, r.hand_x2, r.hand_y2))
    for st, folder in (('r1', 'gwi_shift_v4'), ('r2', 'gwi_shift_r2')):
        s = pd.read_csv(f'{folder}/shifts.csv'); s = s[s.cond.str.startswith('manual')]
        for r in s.itertuples(): rows.append(('hand', st, r.cond, f'{folder}/{r.cond}/{r.image}', r.image, r.hand_x1, r.hand_y1, r.hand_x2, r.hand_y2))
    a = pd.read_csv('gwi_apple_ctrl/positions.csv')
    for obj, folder in (('apple', 'gwi_apple_ctrl'), ('apple_matched', 'gwi_apple_matched'), ('apple_scrambled', 'gwi_apple_scrambled'), ('apple_gray', 'gwi_apple_gray')):
        for r in a.itertuples():
            st = r.cond.split('_')[0]; st = 'grad' if st == 'g' else st; src = r.cond.split('_', 1)[1]
            rows.append((obj, st, src, f'{folder}/{r.cond}/{r.image}', r.image, r.obj_x1, r.obj_y1, r.obj_x2, r.obj_y2))
    return pd.DataFrame(rows, columns=['object', 'set', 'src_cond', 'path', 'image', 'x1', 'y1', 'x2', 'y2'])

def lab(img):  # proper L*a*b* from 8-bit OpenCV Lab
    l = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32); l[..., 0] *= 100 / 255; l[..., 1:] -= 128; return l

def per_image(args):
    image, grp = args
    empty = np.array(Image.open(f'gwi_apple_ctrl/empty/{image}').convert('RGB')); sr = cv2.saliency.StaticSaliencySpectralResidual_create()
    out = []
    for r in grp.itertuples():
        img = np.array(Image.open(r.path).convert('RGB'))
        ok, smap = sr.computeSaliency(cv2.cvtColor(img, cv2.COLOR_RGB2BGR)); smap = cv2.resize(smap.astype(np.float32), (W, H)); smean = smap.mean() + 1e-9
        x1, y1, x2, y2 = [int(round(v)) for v in (r.x1, r.y1, r.x2, r.y2)]; box = np.zeros((H, W), bool); box[max(0, y1 - 4):min(H, y2 + 4), max(0, x1 - 4):min(W, x2 + 4)] = True
        m = (np.abs(img.astype(int) - empty.astype(int)).sum(2) > 12) & box
        m = cv2.morphologyEx(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        o = dict(object=r.object, set=r.set, src_cond=r.src_cond, image=image, area_px=int(m.sum()))
        bx = box & np.ones_like(box); o['sal_box'] = float(smap[max(0, y1):min(H, y2), max(0, x1):min(W, x2)].mean() / smean) if (y2 > y1 and x2 > x1) else np.nan
        if m.sum() >= 30:
            L = lab(img); ring = (cv2.dilate(m.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0) & ~(cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
            o.update(sal_rel=float(smap[m].mean() / smean), dE_ring=float(np.linalg.norm(L[m].mean(0) - L[ring].mean(0))) if ring.any() else np.nan,
                     dL_ring=float(abs(L[m, 0].mean() - L[ring, 0].mean())) if ring.any() else np.nan, L_std=float(L[m, 0].std()))
        out.append(o)
    return out

if __name__ == '__main__':
    I = items(); print('items to measure:', len(I), I.groupby('object').size().to_dict(), flush=True)
    with Pool(8) as p: res = p.map(per_image, list(I.groupby('image')), chunksize=1)
    S = pd.DataFrame([o for r in res for o in r]); S.to_csv(f'{OUT}/salience.csv', index=False)
    print(S.groupby('object')[['sal_rel', 'dE_ring', 'dL_ring', 'L_std', 'area_px']].median().round(2).to_string())
    print('items with too few changed pixels (no measure):', int(S.sal_rel.isna().sum()))
