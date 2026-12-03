"""Builds shift_picker/shift_picker.html: a self-contained page for choosing 4 hand-shift locations per scene by hand.
Uses the same pieces as build_shift_preview_v3.py: the hand(+object) unit in tight_unit/ moves as one block over
shift_preview_v3/images/<img>/removed.png. Nothing is generated here; the page only records (dx, dy) per slot.
Reads only; writes only inside hand_masks_v2_candidates/shift_picker/."""
import os, io, json, base64, numpy as np, cv2, pandas as pd
from PIL import Image
W, H = 750, 600; ORIG = 'data/gwi_originals'; OUT = 'shift_picker'
os.makedirs(OUT, exist_ok=True)
bb = pd.read_csv('annotations/Bounding_boxes_out.csv').set_index('ImageFile')
info = json.load(open('hands_v2.json')); v3 = pd.read_csv('shift_preview_v3/shifts.csv')

def b64(img, fmt, **kw):
    buf = io.BytesIO(); img.save(buf, fmt, **kw); return f'data:image/{fmt.lower()};base64,' + base64.b64encode(buf.getvalue()).decode()

def box(b, p):
    if pd.isna(b.get(p + '_TopLeftX')): return None
    return [float(b[p + '_TopLeftX']), float(b[p + '_TopLeftY']), float(b[p + '_Width']), float(b[p + '_Height'])]

def image_data(n):
    b = bb.loc[n]
    o = np.array(Image.open(f'{ORIG}/{n}').convert('RGB').resize((W, H)))
    base = Image.open(f'shift_preview_v3/images/{n[:-4]}/removed.png').convert('RGB')
    unit = cv2.imread(f'tight_unit/{n}', 0) > 0
    ys, xs = np.where(unit); x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    # same soft alpha as the v3 paste
    al = cv2.GaussianBlur(unit.astype(np.float32), (0, 0), 1.0); al[~(cv2.dilate(unit.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)] = 0
    pad = 4; X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    rgba = np.dstack([o[Y0:Y1, X0:X1], np.rint(al[Y0:Y1, X0:X1] * 255).astype(np.uint8)])
    # body = person minus the hand unit (as in v3); distance-to-body map clipped at 255 px
    person = cv2.imread(f'person_v2/{n}', 0) > 0
    body = person & ~(cv2.dilate(unit.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
    dt = np.clip(cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 5), 0, 255).astype(np.uint8)
    sy, sx = np.where(unit[::2, ::2]); samples = np.stack([sx * 2, sy * 2], 1).tolist()   # unit pixels, image coords
    sug = v3[v3.image == n].sort_values('dist')
    return dict(
        name=n, base=b64(base, 'JPEG', quality=90), cut=b64(Image.fromarray(rgba), 'PNG'), cx=X0, cy=Y0,
        hc=[float(xs.mean()), float(ys.mean())], samples=samples,
        head=box(b, 'HeadGaze'), target=box(b, 'GazedObj'),
        others=[x for x in (box(b, 'CriticalObj'), box(b, 'NonGazedObj')) if x],
        body=b64(Image.fromarray(np.dstack([(body * 255).astype(np.uint8)] * 2), 'LA'), 'PNG'), dt=b64(Image.fromarray(dt), 'PNG'),
        nhands=len(info[n]['hands']),
        v3=[dict(dx=int(r.dx), dy=int(r.dy), dist=int(r.dist), paired=bool(r.paired)) for r in sug.itertuples()])

scenes = []
for s in sorted({n.split('image')[0] for n in info}, key=lambda s: int(s[5:])):
    scenes.append(dict(scene=s, yes=image_data(f'{s}image1_yes.png'), no=image_data(f'{s}image2_no.png'))); print(s, flush=True)

# served page is small; each scene's images and geometry load on demand from data/<scene>.json
os.makedirs(f'{OUT}/data', exist_ok=True)
for s in scenes: json.dump(dict(yes=s['yes'], no=s['no']), open(f"{OUT}/data/{s['scene']}.json", 'w'), separators=(',', ':'))
json.dump(dict(W=W, H=H, scenes=[dict(scene=s['scene'], yes=dict(name=s['yes']['name'], nhands=s['yes']['nhands']),
          no=dict(name=s['no']['name'], nhands=s['no']['nhands'])) for s in scenes]), open(f'{OUT}/data/index.json', 'w'))
import shutil; shutil.copy('shift_picker_template.html', f'{OUT}/shift_picker.html')
sz = [os.path.getsize(f"{OUT}/data/{s['scene']}.json") for s in scenes]
print('page', os.path.getsize(f'{OUT}/shift_picker.html'), 'bytes | per-scene data MB: median', round(np.median(sz) / 1e6, 2), 'max', round(max(sz) / 1e6, 2))
