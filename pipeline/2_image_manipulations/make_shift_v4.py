"""Usage: python make_shift_v4.py [selections.json] [out_dir] [--no-v3]   (defaults = round 1 -> gwi_shift_v4)
Renders the hand-picked shifts (shift_picker) and gathers every comparison image
into one folder per condition, all 750x600 PNG named by the ORIGINAL image name (so head boxes look up as usual):

  gwi_shift_v4/original/       resized original (unedited baseline)
  gwi_shift_v4/repaste_unit/   hand+object removed, then pasted back at (0,0)  (matched control for shifts)
  gwi_shift_v4/manual_s{1-4}/  user's shifts, same paste as v3
  gwi_shift_v4/v3_{100,160,220}/  automatic v3 shifts (copied from shift_preview_v3, already rendered the same way)
  gwi_shift_v4/shifts.csv      one row per image per condition: dx, dy, moved hand box, distances before/after
  gwi_shift_v4/qa/<scene>.png  review sheets

Paste is identical to build_shift_preview_v3.py: tight_unit soft alpha (Gaussian sigma 1, limited to 5x5 dilation)
over shift_preview_v3/images/<img>/removed.png. Never overwrites: refuses if the output folder exists."""
import os, json, shutil, numpy as np, cv2, pandas as pd
from PIL import Image
W, H = 750, 600; DIAG = np.hypot(W, H)
C = 'hand_masks_v2_candidates'; ORIG = 'data/gwi_originals'; OUT = 'gwi_shift_v4'
import sys
SEL = sys.argv[1] if len(sys.argv) > 1 else f'{C}/shift_picker/shift_selections_FINAL_2026-11-10.json'
if len(sys.argv) > 2: OUT = sys.argv[2]
WITH_V3 = '--no-v3' not in sys.argv   # round 2 folder: original + re-pasted + user shifts only
if os.path.exists(OUT): raise SystemExit(f'{OUT} exists; refusing to overwrite')
bb = pd.read_csv('annotations/Bounding_boxes_out.csv').set_index('ImageFile')
info = json.load(open(f'{C}/hands_v2.json')); sel = json.load(open(SEL))['scenes']; v3 = pd.read_csv(f'{C}/shift_preview_v3/shifts.csv')

def box(b, p):
    return np.array([b[p + '_TopLeftX'], b[p + '_TopLeftY'], b[p + '_TopLeftX'] + b[p + '_Width'], b[p + '_TopLeftY'] + b[p + '_Height']], float)

rows = []; sheets = {}
for n in sorted(info):
    b = bb.loc[n]; stem = n[:-4]
    o = np.array(Image.open(f'{ORIG}/{n}').convert('RGB').resize((W, H)))
    base = np.array(Image.open(f'{C}/shift_preview_v3/images/{stem}/removed.png').convert('RGB'))
    unit = cv2.imread(f'{C}/tight_unit/{n}', 0) > 0
    person = cv2.imread(f'{C}/person_v2/{n}', 0) > 0
    body = person & ~(cv2.dilate(unit.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
    dt = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 5)
    ys, xs = np.where(unit); x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    hc = np.array([xs.mean(), ys.mean()])
    head = box(b, 'HeadGaze'); tgt = box(b, 'GazedObj'); headc = (head[:2] + head[2:]) / 2; tgtc = (tgt[:2] + tgt[2:]) / 2
    al = cv2.GaussianBlur(unit.astype(np.float32), (0, 0), 1.0); al[~(cv2.dilate(unit.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)] = 0
    pad = 4; X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad); pa = al[Y0:Y1, X0:X1, None]; pr = o[Y0:Y1, X0:X1]

    def paste(dx, dy):
        out = base.astype(np.float32).copy(); ys_, xs_ = Y0 + dy, X0 + dx; y2, x2 = ys_ + pa.shape[0], xs_ + pa.shape[1]
        a0, a1, b0, b1 = max(0, ys_), min(H, y2), max(0, xs_), min(W, x2)
        q = pa[a0 - ys_:a1 - ys_, b0 - xs_:b1 - xs_]; out[a0:a1, b0:b1] = q * pr[a0 - ys_:a1 - ys_, b0 - xs_:b1 - xs_] + (1 - q) * out[a0:a1, b0:b1]
        return np.rint(out).astype(np.uint8)

    def record(cond, dx, dy, img):
        os.makedirs(f'{OUT}/{cond}', exist_ok=True); Image.fromarray(img).save(f'{OUT}/{cond}/{n}')
        yy, xx = ys + dy, xs + dx; inside = (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
        c = hc + [dx, dy]; hb = [max(0, x0 + dx), max(0, y0 + dy), min(W, x1 + dx), min(H, y1 + dy)]
        rows.append(dict(image=n, scene=n.split('image')[0], condition='present' if 'image1' in n else 'absent', cond=cond, dx=dx, dy=dy,
                         hand_x1=hb[0], hand_y1=hb[1], hand_x2=hb[2], hand_y2=hb[3], off_image=round(1 - inside.mean(), 4),
                         head_d0=np.linalg.norm(hc - headc), head_d1=np.linalg.norm(c - headc),
                         body_d0=float(dt[ys, xs].mean()), body_d1=float(dt[yy[inside], xx[inside]].mean()) if inside.any() else np.nan,
                         target_d0=np.linalg.norm(hc - tgtc), target_d1=np.linalg.norm(c - tgtc)))
        sheets.setdefault(n, []).append((cond, img))

    record('original', 0, 0, o)
    rp = paste(0, 0); assert np.abs(rp.astype(int) - np.array(Image.open(f'{C}/shift_preview_v3/images/{stem}/repaste.png').convert('RGB')).astype(int)).max() <= 1, f'{n}: repaste differs from v3'
    record('repaste_unit', 0, 0, rp)
    for sl in sel[n.split('image')[0]]['slots']:
        p = sl.get(n)
        if p: record(f"manual_s{sl['slot']}", int(p['dx']), int(p['dy']), paste(int(p['dx']), int(p['dy'])))
    for r in (v3[v3.image == n].itertuples() if WITH_V3 else []):
        img = np.array(Image.open(f'{C}/shift_preview_v3/images/{stem}/shift_{r.dist}.png').convert('RGB'))
        assert np.abs(img.astype(int) - paste(int(r.dx), int(r.dy)).astype(int)).max() <= 1, f'{n}: v3 shift_{r.dist} not reproducible'
        record(f'v3_{r.dist}', int(r.dx), int(r.dy), img)

d = pd.DataFrame(rows)
for k in ('head', 'body', 'target'): d[f'{k}_change'] = d[f'{k}_d1'] - d[f'{k}_d0']
d['person_dir'] = np.where(d.cond.str.match('manual|v3_'), np.where(d.head_change > 0, 'farther', 'closer'), '')
d['target_dir'] = np.where(d.cond.str.match('manual|v3_'), np.where(d.target_change > 0, 'farther', 'closer'), '')
d.round(2).to_csv(f'{OUT}/shifts.csv', index=False)

os.makedirs(f'{OUT}/qa', exist_ok=True)
def tile(img, label):
    t = cv2.resize(img, (300, 240), interpolation=cv2.INTER_AREA).copy(); bar = np.zeros((26, 300, 3), np.uint8)
    cv2.putText(bar, label, (5, 18), 0, .5, (255, 255, 255), 1); return np.vstack([bar, t])
for s in sorted({n.split('image')[0] for n in info}, key=lambda s: int(s[5:])):
    rws = []
    for n in (f'{s}image1_yes.png', f'{s}image2_no.png'):
        ts = [tile(im, f"{n.split('image')[1][2:5].strip('.').replace('_','')} {c}") for c, im in sheets[n]]
        rws.append(ts)
    w = max(len(r) for r in rws); blank = np.zeros_like(rws[0][0])
    Image.fromarray(np.vstack([np.hstack(r + [blank] * (w - len(r))) for r in rws])).save(f'{OUT}/qa/{s}.png')
m = d[d.cond.str.startswith('manual')]
print('images per condition:', d.groupby('cond').size().to_dict())
print('manual shifts: farther from person', int((m.person_dir == 'farther').sum()), '/', len(m), '| farther from target', int((m.target_dir == 'farther').sum()),
      '| any part off image', int((m.off_image > 0).sum()))
