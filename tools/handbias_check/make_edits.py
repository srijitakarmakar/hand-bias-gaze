"""Step 2: erase the hands and build the re-pasted control (environment: environments/conda_inpaint.yml, GPU).

For every image with a kept person (detect_hands.py), all detected hands are erased:
  mask    : SAM ViT-B (facebook/sam-vit-base) prompted with the hand's landmark box grown by 15% per side and positive points
            at the palm landmarks (0, 5, 9, 13, 17) and their centroid; the mask is clipped to the hand region (convex hull
            of the landmarks dilated by 15% of the landmark-box diagonal). SAM's three masks are tried in order of predicted
            IoU; the first that covers >= 50% of the hull is used. If no mask does, the image is dropped.
  erase   : the tight mask (union over hands, closed 5x5) dilated by an ellipse of radius 7 px x max(W, H) / 750,
            inpainted with LaMa; only mask pixels are replaced.
  repaste : the erased image with the original hand pasted back through the tight mask (Gaussian-feathered, sigma 1 px),
            so it carries the same inpainting artifacts as the erased image but keeps the hand.
  original: the source image saved as PNG, so all three versions go through the same lossless path.
A person is dropped when the erase mask touches their head box (the edit would change the head crop the models use).
Images with identical content are edited once.

Outputs (in --out, which must not exist yet): images/{original,repaste,erased}/<id>.png, manifest.csv (one row per tested
person: item key, image file id, photo checksum, number of people annotated in the photo, hand boxes, head box, status),
qa/sheet_*.png (40 random photos: original | re-pasted | erased, cropped around the hands). Look through the sheets.
"""
import argparse, hashlib, json, os
import cv2, numpy as np, pandas as pd, torch
from PIL import Image
from transformers import SamModel, SamProcessor
from simple_lama_inpainting import SimpleLama

ap = argparse.ArgumentParser()
ap.add_argument('--images', required=True); ap.add_argument('--detections', required=True, help='output folder of detect_hands.py')
ap.add_argument('--out', required=True); ap.add_argument('--device', default='cuda')
a = ap.parse_args()
if os.path.exists(a.out): raise SystemExit(f'{a.out} exists; choose a new folder')
for d in ('images/original', 'images/repaste', 'images/erased', 'qa'): os.makedirs(f'{a.out}/{d}')

S = pd.read_csv(f'{a.detections}/selection.csv'); LM = json.load(open(f'{a.detections}/landmarks.json'))
md5 = {im: hashlib.md5(open(os.path.join(a.images, im), 'rb').read()).hexdigest() for im in S.image.unique()}
S['photo'] = S.image.map(md5)
S['n_persons_photo'] = S.groupby('photo').person.transform('size')      # people annotated in the photo (all input rows)
K = S[S.keep].copy()
fid = lambda im: im.replace('/', '_').rsplit('.', 1)[0] + '.png'

sam = SamModel.from_pretrained('facebook/sam-vit-base').to(a.device).eval(); pr = SamProcessor.from_pretrained('facebook/sam-vit-base')
lama = SimpleLama(); PALM = [0, 5, 9, 13, 17]

def sam_masks(img, box, pts):
    i = pr(img, input_boxes=[[list(map(float, box))]], input_points=[[[list(map(float, q)) for q in pts]]], return_tensors='pt').to(a.device)
    with torch.no_grad(): o = sam(**i, multimask_output=True)
    ms = pr.image_processor.post_process_masks(o.pred_masks.cpu(), i['original_sizes'].cpu(), i['reshaped_input_sizes'].cpu())[0][0].numpy()
    return ms, o.iou_scores[0, 0].cpu().numpy()

def masks_for(im, pil):
    H, W = pil.height, pil.width; tight = np.zeros((H, W), bool)
    for hd in LM[im]['hands']:
        L = np.array(hd['landmarks_px']); x0, y0 = L.min(0); x1, y1 = L.max(0); gx, gy = .15 * (x1 - x0), .15 * (y1 - y0)
        box = (max(0, x0 - gx), max(0, y0 - gy), min(W - 1, x1 + gx), min(H - 1, y1 + gy))
        hull = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(hull, cv2.convexHull(np.rint(L).astype(np.int32)), 1); hull = hull > 0
        rad = max(3, int(round(.15 * np.hypot(x1 - x0, y1 - y0))))
        R = cv2.dilate(hull.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))) > 0
        ms, sc = sam_masks(pil, box, [L[j] for j in PALM] + [L[PALM].mean(0)]); chosen = None
        for j in np.argsort(-sc):
            t = ms[j] & R
            if (t & hull).sum() / max(1, hull.sum()) >= .5: chosen = t; break
        if chosen is None: return None, None
        tight |= chosen
    tight = cv2.morphologyEx(tight.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    rr = max(1, int(round(7 * max(W, H) / 750)))
    er = cv2.dilate(tight.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))) > 0
    return tight, er

rows, done, tiles = [], {}, []
qa = set(np.random.default_rng(0).choice(K.photo.unique(), min(40, K.photo.nunique()), replace=False))
for n, (im, g) in enumerate(K.groupby('image', sort=True)):
    ph = g.photo.iloc[0]
    if ph not in done:   # edit each distinct photo once
        pil = Image.open(os.path.join(a.images, im)).convert('RGB'); o = np.array(pil); H, W = o.shape[:2]
        tight, er_m = masks_for(im, pil)
        if tight is None: done[ph] = None
        else:
            r = np.array(lama(pil, Image.fromarray(er_m.astype(np.uint8) * 255)))[:H, :W]; er = o.copy(); er[er_m] = r[er_m]
            al = cv2.GaussianBlur(tight.astype(np.float32), (0, 0), 1.0); al[~(cv2.dilate(tight.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)] = 0
            rp = np.rint(al[..., None] * o + (1 - al[..., None]) * er).astype(np.uint8)
            done[ph] = (o, rp, er, er_m)
            if ph in qa:
                ys, xs = np.where(er_m); s = max(np.ptp(xs), np.ptp(ys)) * 1.5 + 30; cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
                x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2)); x1, y1 = int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
                t = [cv2.resize(x[y0:y1, x0:x1], (220, 220), interpolation=cv2.INTER_CUBIC) for x in (o, rp, er)]
                bar = np.zeros((18, 660, 3), np.uint8); cv2.putText(bar, f'{im}  (original | re-pasted | erased)', (4, 13), 0, .4, (255, 255, 255), 1)
                tiles.append(np.vstack([bar, np.hstack(t)]))
    ed = done[ph]
    if ed is not None:
        for d, x in zip(('original', 'repaste', 'erased'), ed[:3]): Image.fromarray(x).save(f'{a.out}/images/{d}/{fid(im)}')
    for r in g.itertuples(index=False):
        status = 'mask_failed' if ed is None else 'ok'
        ov = 0 if ed is None else int(ed[3][int(r.head_y0):int(r.head_y1), int(r.head_x0):int(r.head_x1)].sum())
        if ov > 0: status = 'erase_touches_head'
        rows.append(dict(item=r.image if (S.image == r.image).sum() == 1 else f'{r.image}#{r.person}', image=r.image, person=r.person,
                         file=fid(im), photo=ph, n_persons_photo=r.n_persons_photo, W=r.W, H=r.H,
                         head_x0=r.head_x0, head_y0=r.head_y0, head_x1=r.head_x1, head_y1=r.head_y1, hand_boxes_norm=r.hand_boxes_norm,
                         erase_px=0 if ed is None else int(ed[3].sum()), head_overlap_px=ov, status=status, usable=status == 'ok'))
    if n % 100 == 0: print(n, im, flush=True)
M = pd.DataFrame(rows); M.to_csv(f'{a.out}/manifest.csv', index=False)
for k in range(0, len(tiles), 10): Image.fromarray(np.vstack(tiles[k:k + 10])).save(f'{a.out}/qa/sheet_{k // 10 + 1}.png')
print(f'kept persons {len(M)} | usable {int(M.usable.sum())} ({M[M.usable].photo.nunique()} photos) | '
      f'mask failed {int((M.status == "mask_failed").sum())} | erase touches head {int((M.status == "erase_touches_head").sum())}')
