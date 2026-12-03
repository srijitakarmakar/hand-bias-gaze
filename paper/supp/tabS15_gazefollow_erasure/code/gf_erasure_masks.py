"""Step 2 of the GazeFollow-test counterfactual hand erasure (inpaint env, GPU): masks + contact sheets ONLY.
No inpainting here; that waits for the user's spot-check.

Per hand (all detected hands in each keep_strict image are erased):
  prompt  : SAM ViT-B (facebook/sam-vit-base, as for GWI) with a box = landmark extent grown by 15% per side,
            plus positive points at the palm landmarks (0 wrist, 5, 9, 13, 17) and their centroid.
  region  : R = convex hull of the 21 landmarks, dilated by 15% of the landmark-box diagonal (min 3 px).
            The SAM mask is clipped to R, so the arm and objects reaching out of the hand are not erased.
            Held objects partly inside R (between fingers) can still be caught -> spot-check.
  choice  : SAM's 3 masks in order of predicted IoU; take the first whose clipped part covers >= 50% of the hull.
  fail    : no mask reaches 50% hull coverage -> image dropped (failed masks are dropped, not fixed).
  flags   : 'leak' = > 50% of the chosen SAM mask lies outside R (SAM grabbed arm/object/person; clipped);
            'tiny' = hull < 100 px.
tight mask = union over hands, closed (5x5). erase mask = tight dilated by an ellipse of radius 7 px x max(W,H)/750
(make_erasure_v3 used radius 7 at 750 px).
Outputs (gf_erasure/, refuses to overwrite masks/): masks/tight/, masks/erase/ (<path with / -> _>.png),
masks.csv (per image), hands.csv (per hand), qa/all/sheet_XXX.png (one tile per photo), qa/spotcheck/ (100 random photos, seed 0),
qa/flagged/ (failed + leak), qa/index.csv (sheet, slot -> path).
Tile legend: green = tight hand mask, yellow = erase-mask outline, cyan = head box, magenta = annotator gaze points.
"""
import os, json, numpy as np, cv2, torch, pandas as pd
from PIL import Image
from transformers import SamModel, SamProcessor

ROOT = '.'; SRC = f'{ROOT}/splits/full'; IN = f'{ROOT}/gf_erasure'
OUT = os.environ.get('GFE_OUT', IN)  # override only for smoke tests
if os.path.exists(f'{OUT}/masks'):
    raise SystemExit(f'{OUT}/masks exists; refusing to overwrite')
for d in ('masks/tight', 'masks/erase', 'qa/all', 'qa/spotcheck', 'qa/flagged'):
    os.makedirs(f'{OUT}/{d}')
sel = pd.read_csv(f'{IN}/selection.csv'); sel = sel[sel.keep_strict].reset_index(drop=True)
if os.environ.get('GFE_LIMIT'): sel = sel.head(int(os.environ['GFE_LIMIT']))
LM = json.load(open(f'{IN}/landmarks.json'))
ann = {d['path']: d for d in json.load(open(f'{SRC}/test_preprocessed.json'))}
dev = 'cuda'; m = SamModel.from_pretrained('facebook/sam-vit-base').to(dev).eval(); pr = SamProcessor.from_pretrained('facebook/sam-vit-base')
PALM = [0, 5, 9, 13, 17]
fid = lambda p: p.replace('/', '_').replace('.jpg', '.png')

def sam(img, box, pts):
    i = pr(img, input_boxes=[[list(map(float, box))]], input_points=[[[list(map(float, q)) for q in pts]]], return_tensors='pt').to(dev)
    with torch.no_grad(): o = m(**i, multimask_output=True)
    ms = pr.image_processor.post_process_masks(o.pred_masks.cpu(), i['original_sizes'].cpu(), i['reshaped_input_sizes'].cpu())[0][0].numpy()
    return ms, o.iou_scores[0, 0].cpu().numpy()

def tile(o, tight, er, p, tag):
    W, H = o.shape[1], o.shape[0]; v = o.copy(); h = ann[p]['heads'][0]
    for msk, col, th in ((er, (255, 255, 0), 1), (tight, (0, 255, 0), 1)):
        c, _ = cv2.findContours(msk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(v, c, -1, col, th)
    b = list(map(int, h['bbox'])); cv2.rectangle(v, (b[0], b[1]), (b[2], b[3]), (0, 255, 255), 1)
    for x, y in zip(h['gazex'], h['gazey']): cv2.circle(v, (int(x), int(y)), 3, (255, 0, 255), -1)
    f = min(360 / W, 240 / H); full = cv2.resize(v, (max(1, int(W * f)), max(1, int(H * f))), interpolation=cv2.INTER_AREA)
    full = np.pad(full, ((0, 240 - full.shape[0]), (0, 360 - full.shape[1]), (0, 0)))
    ys, xs = np.where(er); cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    s = max(xs.max() - xs.min(), ys.max() - ys.min()) * 1.6 + 20
    x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2)); x1, y1 = int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
    crop = cv2.resize(v[y0:y1, x0:x1], (240, 240), interpolation=cv2.INTER_CUBIC)
    t = np.hstack([full, np.full((240, 4, 3), 255, np.uint8), crop])
    bar = np.zeros((22, t.shape[1], 3), np.uint8); cv2.putText(bar, f'{tag}  {p}', (4, 16), 0, .45, (255, 255, 255), 1)
    return np.vstack([bar, t])

def sheets(items, folder, per=18, cols=3):
    idx = []
    for k in range(0, len(items), per):
        tiles = [t for _, t in items[k:k + per]]; tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
        rows = [np.hstack([np.pad(x, ((4, 4), (4, 4), (0, 0)), constant_values=255) for x in tiles[r:r + cols]]) for r in range(0, len(tiles), cols)]
        Image.fromarray(np.vstack(rows)).save(f'{folder}/sheet_{k // per + 1:03d}.png')
        idx += [(f'sheet_{k // per + 1:03d}', j + 1, p) for j, (p, _) in enumerate(items[k:k + per])]
    return idx

img_rows, hand_rows, tiles = [], [], {}
for n, r in enumerate(sel.itertuples(index=False)):
    p = r.path; pil = Image.open(f'{SRC}/{p}').convert('RGB'); o = np.array(pil); H, W = o.shape[:2]
    tight = np.zeros((H, W), bool); fails = 0; flags = set()
    for k, hd in enumerate(LM[p]['hands']):
        L = np.array(hd['landmarks_px']); x0, y0 = L.min(0); x1, y1 = L.max(0); gx, gy = .15 * (x1 - x0), .15 * (y1 - y0)
        box = (max(0, x0 - gx), max(0, y0 - gy), min(W - 1, x1 + gx), min(H - 1, y1 + gy))
        hull = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(hull, cv2.convexHull(np.rint(L).astype(np.int32)), 1); hull = hull > 0
        rad = max(3, int(round(.15 * np.hypot(x1 - x0, y1 - y0))))
        R = cv2.dilate(hull.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))) > 0
        pts = [L[j] for j in PALM] + [L[PALM].mean(0)]
        ms, sc = sam(pil, box, pts); chosen = None
        for j in np.argsort(-sc):
            t = ms[j] & R; cov = (t & hull).sum() / max(1, hull.sum())
            if cov >= .5:
                chosen = t; leak = 1 - t.sum() / max(1, ms[j].sum()); break
        st = 'ok' if chosen is not None else 'fail'
        hf = []
        if chosen is None: fails += 1
        else:
            tight |= chosen
            if leak > .5: hf.append('leak')
        if hull.sum() < 100: hf.append('tiny')
        flags |= set(hf)
        hand_rows.append(dict(path=p, hand=k, status=st, flags='|'.join(hf), hull_px=int(hull.sum()),
                              mask_px=int(chosen.sum()) if chosen is not None else 0,
                              leak=round(float(leak), 3) if chosen is not None else np.nan, sam_iou=round(float(sc.max()), 3)))
    tight = cv2.morphologyEx(tight.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    rr = max(1, int(round(7 * max(W, H) / 750)))
    er = cv2.dilate(tight.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))) > 0
    status = 'fail' if fails else 'ok'
    cv2.imwrite(f'{OUT}/masks/tight/{fid(p)}', tight.astype(np.uint8) * 255); cv2.imwrite(f'{OUT}/masks/erase/{fid(p)}', er.astype(np.uint8) * 255)
    img_rows.append(dict(path=p, W=W, H=H, n_hands=len(LM[p]['hands']), status=status, flags='|'.join(sorted(flags)),
                         tight_px=int(tight.sum()), erase_px=int(er.sum()), erase_frac=round(er.sum() / (W * H), 4)))
    if er.any(): tiles[p] = tile(o, tight, er, p, f'#{n} {status} {"|".join(sorted(flags))}')
    if n % 100 == 0: print(n, p, status, flush=True)

df = pd.DataFrame(img_rows); df.to_csv(f'{OUT}/masks.csv', index=False); pd.DataFrame(hand_rows).to_csv(f'{OUT}/hands.csv', index=False)
import hashlib
md5 = {p: hashlib.md5(open(f'{SRC}/{p}', 'rb').read()).hexdigest() for p in sel.path}
df['photo_md5'] = df.path.map(md5); df.to_csv(f'{OUT}/masks.csv', index=False)
first = df.drop_duplicates('photo_md5').path.tolist()  # one representative image per photo for the sheets
order = [p for p in first if p in tiles]
idx = [('all',) + x for x in sheets([(p, tiles[p]) for p in order], f'{OUT}/qa/all')]
ok = df[(df.status == 'ok') & df.path.isin(first)].path.tolist(); rs = np.random.default_rng(0); spot = sorted(rs.choice(ok, size=min(100, len(ok)), replace=False))
idx += [('spotcheck',) + x for x in sheets([(p, tiles[p]) for p in spot], f'{OUT}/qa/spotcheck')]
fl = df[df.path.isin(first) & ((df.status == 'fail') | df['flags'].str.contains('leak', na=False))].path.tolist()
if fl: idx += [('flagged',) + x for x in sheets([(p, tiles[p]) for p in fl if p in tiles], f'{OUT}/qa/flagged')]
pd.DataFrame(idx, columns=['set', 'sheet', 'slot', 'path']).to_csv(f'{OUT}/qa/index.csv', index=False)
hd = pd.DataFrame(hand_rows)
print(f'photos {df.photo_md5.nunique()} | images {len(df)} | ok {sum(df.status == "ok")} | failed {sum(df.status == "fail")} | hands ok {sum(hd.status == "ok")}/{len(hd)}')
print(f'flags: leak {hd["flags"].str.contains("leak").sum()} hands, tiny {hd["flags"].str.contains("tiny").sum()} hands')
print(f'erase mask, share of image: median {df.erase_frac.median():.4f}, 90th pct {df.erase_frac.quantile(.9):.4f}')
