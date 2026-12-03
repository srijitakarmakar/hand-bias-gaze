"""Step 3 of the GazeFollow-test counterfactual hand erasure (inpaint env, GPU): LaMa erase + re-pasted control,
same logic as make_erasure_v3.py, on the 1,196 usable images (status ok, erase mask not touching the head box).
erased  : LaMa inpaint of the erase mask (tight SAM hand mask dilated 7 px x max(W,H)/750); only mask pixels replaced.
repaste : erased image with the original hand pasted back through the tight mask (Gaussian-feathered, sigma 1 px,
          limited to a 5x5 dilation of the tight mask), as in make_erasure_v3.
original: the source JPEG decoded and saved as PNG, so all three versions go through the same lossless path.
Edits are made once per unique photo (md5) and written for every annotated person of that photo (identical pixels).
Output: gf_erasure/images/{original,repaste,erased}/<path with / -> _>.png, gf_erasure/images/edits.csv,
        gf_erasure/qa_edits/sheet_*.png (40 random photos: original | re-pasted | erased, crop around the hands).
Refuses to overwrite gf_erasure/images."""
import os, numpy as np, cv2, pandas as pd
from PIL import Image
from simple_lama_inpainting import SimpleLama
ROOT = '.'; SRC = f'{ROOT}/splits/full'; IN = f'{ROOT}/gf_erasure'; OUT = f'{IN}/images'
if os.path.exists(OUT): raise SystemExit(f'{OUT} exists; refusing to overwrite')
for d in ('original', 'repaste', 'erased'): os.makedirs(f'{OUT}/{d}')
os.makedirs(f'{IN}/qa_edits', exist_ok=True)
m = pd.read_csv(f'{IN}/masks_headcheck.csv'); m = m[(m.status == 'ok') & ~m.head_overlap].reset_index(drop=True)
fid = lambda p: p.replace('/', '_').replace('.jpg', '.png')
lama = SimpleLama(); rows = []; tiles = []
qa = set(np.random.default_rng(0).choice(m.photo_md5.unique(), 40, replace=False))
for k, (md5, g) in enumerate(m.groupby('photo_md5', sort=False)):
    p0 = g.path.iloc[0]; pil = Image.open(f'{SRC}/{p0}').convert('RGB'); o = np.array(pil); H, W = o.shape[:2]
    tight = cv2.imread(f'{IN}/masks/tight/{fid(p0)}', 0) > 0; er_m = cv2.imread(f'{IN}/masks/erase/{fid(p0)}', 0) > 0
    r = np.array(lama(pil, Image.fromarray(er_m.astype(np.uint8) * 255)))[:H, :W]; er = o.copy(); er[er_m] = r[er_m]
    a = cv2.GaussianBlur(tight.astype(np.float32), (0, 0), 1.0); a[~(cv2.dilate(tight.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)] = 0; a = a[..., None]
    rp = np.rint(a * o + (1 - a) * er).astype(np.uint8)
    for p in g.path:
        for d, im in (('original', o), ('repaste', rp), ('erased', er)): Image.fromarray(im).save(f'{OUT}/{d}/{fid(p)}')
        rows.append(dict(path=p, photo_md5=md5, W=W, H=H, erase_px=int(er_m.sum()),
                         erase_mean_abs_change=round(float(np.abs(er.astype(int) - o.astype(int))[er_m].mean()), 2),
                         repaste_px_differing=int((np.abs(rp.astype(int) - o.astype(int)).sum(2) > 0).sum())))
    if md5 in qa:
        ys, xs = np.where(er_m); s = max(np.ptp(xs), np.ptp(ys)) * 1.5 + 30; cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2)); x1, y1 = int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
        t = [cv2.resize(x[y0:y1, x0:x1], (220, 220), interpolation=cv2.INTER_CUBIC) for x in (o, rp, er)]
        bar = np.zeros((18, 660, 3), np.uint8); cv2.putText(bar, f'{p0}  (original | re-pasted | erased)', (4, 13), 0, .4, (255, 255, 255), 1)
        tiles.append(np.vstack([bar, np.hstack(t)]))
    if k % 100 == 0: print(k, p0, flush=True)
pd.DataFrame(rows).to_csv(f'{OUT}/edits.csv', index=False)
for k in range(0, len(tiles), 10): Image.fromarray(np.vstack(tiles[k:k + 10])).save(f'{IN}/qa_edits/sheet_{k // 10 + 1}.png')
d = pd.DataFrame(rows)
print(f'done: {d.photo_md5.nunique()} photos, {len(d)} images x 3 versions | erase mean |change| median {d.erase_mean_abs_change.median():.1f} '
      f'| re-pasted pixels differing from original, median {int(d.repaste_px_differing.median())}')
