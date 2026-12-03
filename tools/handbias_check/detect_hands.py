"""Step 1: detect hands and choose which people to test (environment: environments/conda_handdetect.yml, CPU).

Runs MediaPipe Hand Landmarker on every image (num_hands=4, min_hand_detection_confidence=0.3, the settings of the paper).
A hand's box is the extent of its 21 landmarks; the hand region used for scoring is that box padded by 0.02 (normalized).

Which people are tested:
  with --gaze : a person is kept if every annotated gaze point lies more than 0.05 (normalized) from every padded hand box,
                so that no annotator chose a hand (Suppl. Sec. E). Hands near the gaze target are then never erased.
  without     : every person in an image with at least one hand is kept. Predictions on a hand are then not necessarily
                errors (people do look at their hands); rely on the erasure test, not on the raw rate (see README).
Images without a detected hand are not tested.

Inputs
  --images  folder with the images (paths in persons.csv are relative to it)
  --persons CSV: image, person, head_x0, head_y0, head_x1, head_y1 (head box in pixels; one row per person to test)
  --gaze    optional CSV: image, person, x, y (gaze points in pixels; several rows per person for several annotators)
  --hand-model  MediaPipe hand_landmarker.task
Outputs (in --out, which must not exist yet): landmarks.json (per image), selection.csv (per person)
"""
import argparse, json, os
import cv2, numpy as np, pandas as pd
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

ap = argparse.ArgumentParser()
ap.add_argument('--images', required=True); ap.add_argument('--persons', required=True); ap.add_argument('--gaze')
ap.add_argument('--hand-model', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args()
if os.path.exists(a.out): raise SystemExit(f'{a.out} exists; choose a new folder')
os.makedirs(a.out)

P = pd.read_csv(a.persons)
G = pd.read_csv(a.gaze) if a.gaze else None
det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=mpp.BaseOptions(model_asset_path=a.hand_model), num_hands=4, min_hand_detection_confidence=0.3,
    running_mode=vision.RunningMode.IMAGE))

def pbdist(px, py, b):   # distance from a point to a box (0 inside)
    dx = max(b[0] - px, 0, px - b[2]); dy = max(b[1] - py, 0, py - b[3]); return float(np.hypot(dx, dy))

LM = {}
for im in sorted(P.image.unique()):
    img = cv2.imread(os.path.join(a.images, im))
    if img is None: raise SystemExit(f'cannot read {im}')
    H, W = img.shape[:2]
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    hands = []
    for k, lms in enumerate(res.hand_landmarks or []):
        hs = res.handedness[k][0] if res.handedness else None
        hands.append({'landmarks_px': [[l.x * W, l.y * H] for l in lms], 'handedness': hs.category_name if hs else None,
                      'score': float(hs.score) if hs else None})
    LM[im] = {'W': W, 'H': H, 'hands': hands}
det.close()

def padded_boxes(im):
    W, H = LM[im]['W'], LM[im]['H']; out = []
    for h in LM[im]['hands']:
        L = np.array(h['landmarks_px']); x0, y0 = L.min(0); x1, y1 = L.max(0)
        out.append((max(0, x0 / W - .02), max(0, y0 / H - .02), min(1, x1 / W + .02), min(1, y1 / H + .02)))
    return out

rows = []
for r in P.itertuples(index=False):
    W, H = LM[r.image]['W'], LM[r.image]['H']; B = padded_boxes(r.image)
    row = dict(image=r.image, person=r.person, W=W, H=H, head_x0=r.head_x0, head_y0=r.head_y0, head_x1=r.head_x1, head_y1=r.head_y1,
               n_hands=len(B), hand_boxes_norm=json.dumps([[round(v, 6) for v in b] for b in B]))
    if G is not None:
        g = G[(G.image == r.image) & (G.person == r.person)]
        xs, ys = g.x.values / W, g.y.values / H
        d = min((pbdist(x, y, b) for b in B for x, y in zip(xs, ys)), default=np.nan)
        row.update(n_gaze_points=len(g), min_gaze_hand_dist=d, keep=bool(len(g) > 0 and d > 0.05))
    else:
        row.update(n_gaze_points=0, min_gaze_hand_dist=np.nan, keep=bool(B))
    rows.append(row)
json.dump(LM, open(f'{a.out}/landmarks.json', 'w'))
S = pd.DataFrame(rows); S.to_csv(f'{a.out}/selection.csv', index=False)
print(f'{P.image.nunique()} images, {len(S)} persons | with a hand: {int((S.n_hands > 0).sum())} | kept: {int(S.keep.sum())}'
      + ('' if G is not None else '  (no gaze annotations: every person with a hand in the image is kept)'))
