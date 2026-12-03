"""Background-patch control (inpaint env, LaMa only): does ANY inpainting edit move predictions, or only erasing the hand?
For each of the 52 GWI images, the image's own hand-erasure patch (tight hand outline dilated 7 px, exactly the hand part
of the make_erasure_v3 erase mask) is translated to the background and LaMa-filled there; the hand is untouched.
Placement: 3 random translations per image (seed 0), each keeping the whole patch inside the image and >= 25 px away from
  - the detected hand box (bbox of tight_unit = hand + held object; the box all hand measures use),
  - the target (GazedObj box), the head (HeadGaze box), the gazer's person mask (person_v2), and mirror hands.
Edit: LaMa on the original with the moved patch as the mask; only patch pixels are replaced (as in make_erasure_v3).
Output: gwi_bgpatch/{original,p1,p2,p3}/ (750x600 PNG, original names, ready for run_models_v5.py),
        gwi_bgpatch/placements.csv, gwi_bgpatch/qa/sheet_*.png. Never touches existing folders."""
import os, json, numpy as np, cv2, pandas as pd
from PIL import Image
from simple_lama_inpainting import SimpleLama
W, H = 750, 600; ROOT = '.'; ORIG = 'data/gwi_originals'
C = f'{ROOT}/hand_masks_v2_candidates'; OUT = f'{ROOT}/gwi_bgpatch'; K = 3; MARGIN = 25; SEED = 0
if os.path.exists(OUT): raise SystemExit(f'{OUT} exists; refusing to overwrite')
for d in ['original', 'qa'] + [f'p{k + 1}' for k in range(K)]: os.makedirs(f'{OUT}/{d}')
bb = pd.read_csv('annotations/Bounding_boxes_out.csv').set_index('ImageFile')
info = json.load(open(f'{C}/hands_v2.json')); lama = SimpleLama(); rng = np.random.default_rng(SEED)
k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)); kM = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * MARGIN + 1,) * 2)

def rect(m, x, y, w, h):
    m[max(0, int(y)):min(H, int(np.ceil(y + h))), max(0, int(x)):min(W, int(np.ceil(x + w)))] = True

rows, tiles = [], []
for n in sorted(info):
    pil = Image.open(f'{ORIG}/{n}').convert('RGB').resize((W, H)); o = np.array(pil); b = bb.loc[n]
    hand = cv2.imread(f'{C}/tight_hand/{n}', 0) > 0; unit = cv2.imread(f'{C}/tight_unit/{n}', 0) > 0
    lab = cv2.imread(f'{C}/labels_v2/{n}', 0); mir = np.zeros((H, W), bool)
    for mm in info[n]['mirror']: mir |= lab == mm
    patch = cv2.dilate(hand.astype(np.uint8), k7) > 0                      # = hand part of the v3 erase mask
    ys, xs = np.where(patch); px0, py0, px1, py1 = xs.min(), ys.min(), xs.max(), ys.max(); pm = patch[py0:py1 + 1, px0:px1 + 1]
    ex = np.zeros((H, W), bool); uy, ux = np.where(unit); ex[uy.min():uy.max() + 1, ux.min():ux.max() + 1] = True
    rect(ex, b.GazedObj_TopLeftX, b.GazedObj_TopLeftY, b.GazedObj_Width, b.GazedObj_Height)
    rect(ex, b.HeadGaze_TopLeftX, b.HeadGaze_TopLeftY, b.HeadGaze_Width, b.HeadGaze_Height)
    ex |= cv2.imread(f'{C}/person_v2/{n}', 0) > 0; ex |= mir | patch
    ex = cv2.dilate(ex.astype(np.uint8), kM) > 0
    ii = cv2.integral(ex.astype(np.uint8)); ph, pw = pm.shape; cands = []
    for y in range(0, H - ph + 1, 5):                                     # cheap bbox pre-filter, then exact mask test
        for x in range(0, W - pw + 1, 5):
            if ii[y + ph, x + pw] - ii[y, x + pw] - ii[y + ph, x] + ii[y, x] < pm.sum():
                if not (ex[y:y + ph, x:x + pw] & pm).any(): cands.append((x, y))
    pick = [cands[i] for i in rng.choice(len(cands), size=min(K, len(cands)), replace=False)] if cands else []
    Image.fromarray(o).save(f'{OUT}/original/{n}'); row_t = [cv2.resize(o, (250, 200), interpolation=cv2.INTER_AREA)]
    hx, hy = b.HeadGaze_TopLeftX + b.HeadGaze_Width / 2, b.HeadGaze_TopLeftY + b.HeadGaze_Height / 2
    for k in range(K):
        if k >= len(pick):
            rows.append(dict(image=n, placement=f'p{k + 1}', status='no_room', n_candidates=len(cands))); row_t.append(np.zeros((200, 250, 3), np.uint8)); continue
        x, y = pick[k]; m = np.zeros((H, W), bool); m[y:y + ph, x:x + pw] = pm
        r = np.array(lama(pil, Image.fromarray(m.astype(np.uint8) * 255)))[:H, :W]; e = o.copy(); e[m] = r[m]
        Image.fromarray(e).save(f'{OUT}/p{k + 1}/{n}')
        cy, cx = y + ph / 2, x + pw / 2
        rows.append(dict(image=n, placement=f'p{k + 1}', status='ok', n_candidates=len(cands), dx=int(x - px0), dy=int(y - py0),
                         patch_px=int(m.sum()), head_dist_px=round(float(np.hypot(cx - hx, cy - hy)), 1),
                         hand_head_dist_px=round(float(np.hypot((px0 + px1) / 2 - hx, (py0 + py1) / 2 - hy)), 1),
                         mean_abs_change=round(float(np.abs(e.astype(int) - o.astype(int))[m].mean()), 2)))
        v = e.copy(); c, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(v, c, -1, (255, 255, 0), 2)
        row_t.append(cv2.resize(v, (250, 200), interpolation=cv2.INTER_AREA))
    bar = np.zeros((18, 250 * (K + 1), 3), np.uint8); cv2.putText(bar, n, (4, 13), 0, .4, (255, 255, 255), 1)
    tiles.append(np.vstack([bar, np.hstack(row_t)])); print(n, 'candidates', len(cands), flush=True)
for k in range(0, len(tiles), 13): Image.fromarray(np.vstack(tiles[k:k + 13])).save(f'{OUT}/qa/sheet_{k // 13 + 1}.png')
df = pd.DataFrame(rows); df.to_csv(f'{OUT}/placements.csv', index=False); ok = df[df.status == 'ok']
print(f'done: {len(ok)}/{len(df)} placements | no room: {(df.status != "ok").sum()} | patch head distance median {ok.head_dist_px.median():.0f} px '
      f'(hand median {ok.hand_head_dist_px.median():.0f}) | mean abs pixel change in patch median {ok.mean_abs_change.median():.1f}')
