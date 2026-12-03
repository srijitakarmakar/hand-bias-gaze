"""Step 1 of the GazeFollow-test counterfactual hand erasure (handdetect env, CPU).

Re-runs MediaPipe Hand Landmarker on the 2,244 GazeFollow test images with a detected hand, with the
same config as testset_allhands.py / handbias_full.py (num_hands=4, min_hand_detection_confidence=0.3),
and saves all 21 landmarks per hand (needed as SAM point prompts). Checks that the boxes reproduce
testset_allhands.json, then applies the selection rule.

Selection (the training `nohand` rule, applied to every test annotator point):
  hand box = landmark extent padded by 0.02 (normalized, clipped to [0,1])   [handbias_full.py]
  keep image if EVERY annotator gaze point is > 0.05 (normalized Euclidean) from EVERY padded hand box.
  Also stored: the looser flag using the mean annotator point (keep_mean).
Outputs (new folder, refuses to overwrite): gf_erasure/landmarks.json, gf_erasure/selection.csv
"""
import os, json, cv2, numpy as np, pandas as pd
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from tqdm import tqdm

ROOT = '.'
SRC = f'{ROOT}/splits/full'
OUT = f'{ROOT}/gf_erasure'
if os.path.exists(f'{OUT}/selection.csv'):
    raise SystemExit(f'{OUT}/selection.csv exists; refusing to overwrite')
os.makedirs(OUT, exist_ok=True)

old = json.load(open(f'{ROOT}/testset_allhands.json'))
ann = {d['path']: d for d in json.load(open(f'{SRC}/test_preprocessed.json'))}
opt = vision.HandLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=f'{ROOT}/hand_landmarker.task'),
                                   num_hands=4, min_hand_detection_confidence=0.3, running_mode=vision.RunningMode.IMAGE)
det = vision.HandLandmarker.create_from_options(opt)

def pbdist(px, py, b):
    dx = max(b[0] - px, 0, px - b[2]); dy = max(b[1] - py, 0, py - b[3]); return float(np.hypot(dx, dy))

lm_out, rows, mism = {}, [], 0
for p in tqdm(sorted(old)):
    img = cv2.imread(os.path.join(SRC, p)); H, W = img.shape[:2]
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    hands = []
    for k, lms in enumerate(res.hand_landmarks or []):
        pts = [[l.x * W, l.y * H] for l in lms]
        hs = res.handedness[k][0] if res.handedness else None
        hands.append({'landmarks_px': pts, 'handedness': hs.category_name if hs else None,
                      'score': float(hs.score) if hs else None})
    boxes = [[min(q[0] for q in h['landmarks_px']), min(q[1] for q in h['landmarks_px']),
              max(q[0] for q in h['landmarks_px']), max(q[1] for q in h['landmarks_px'])] for h in hands]
    same = len(boxes) == len(old[p]) and all(np.allclose(a, b, atol=0.5) for a, b in zip(boxes, old[p]))
    mism += not same
    lm_out[p] = {'W': W, 'H': H, 'hands': hands, 'reproduces_testset_allhands': bool(same)}
    h = ann[p]['heads'][0]; xs, ys = np.array(h['gazex_norm']), np.array(h['gazey_norm'])
    B = [(max(0, b[0] / W - .02), max(0, b[1] / H - .02), min(1, b[2] / W + .02), min(1, b[3] / H + .02)) for b in boxes]
    d_all = min((pbdist(x, y, b) for b in B for x, y in zip(xs, ys)), default=np.nan)
    d_mean = min((pbdist(xs.mean(), ys.mean(), b) for b in B), default=np.nan)
    rows.append(dict(path=p, W=W, H=H, n_hands=len(boxes), n_annot=len(xs), min_dist_allpts=d_all, min_dist_meanpt=d_mean,
                     keep_strict=bool(d_all > 0.05), keep_mean=bool(d_mean > 0.05), reproduces=bool(same)))
det.close()
json.dump(lm_out, open(f'{OUT}/landmarks.json', 'w'))
df = pd.DataFrame(rows); df.to_csv(f'{OUT}/selection.csv', index=False)
print(f'images {len(df)} | boxes differ from testset_allhands.json: {mism}')
print(f'keep_strict {df.keep_strict.sum()} | keep_mean {df.keep_mean.sum()} | hands in strict set {df[df.keep_strict].n_hands.sum()}')
