import os, cv2, numpy as np, pandas as pd
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from tqdm import tqdm

SRC = 'data/gazefollow'
IMG_ROOT = SRC
MODEL_PATH = 'third_party/mediapipe/hand_landmarker.task'
OUT = 'handhead_distance.csv'

# release annotations (17 cols) — has real head bbox in PIXEL coords + inout
cols = ['path','idx','body_x','body_y','body_w','body_h','eye_x','eye_y',
        'gaze_x','gaze_y','hx_min','hy_min','hx_max','hy_max','inout','source','meta']
train = pd.read_csv(f'{SRC}/train_annotations_release.txt', header=None, names=cols, index_col=False)

# single-person only, in-frame only (matches the analysis set)
counts = train['path'].value_counts()
single = set(counts[counts==1].index)
train = train[train['path'].isin(single) & (train['inout']==1)].reset_index(drop=True)
print(f"single-person in-frame images: {len(train)}")

def make_detector():
    bo = python.BaseOptions(model_asset_path=MODEL_PATH)
    opt = vision.HandLandmarkerOptions(base_options=bo, num_hands=4,
            min_hand_detection_confidence=0.3, running_mode=vision.RunningMode.IMAGE)
    return vision.HandLandmarker.create_from_options(opt)

def hand_centers(img_bgr, det):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    centers = []
    if r.hand_landmarks:
        for lms in r.hand_landmarks:
            xs=[l.x for l in lms]; ys=[l.y for l in lms]
            centers.append(((min(xs)+max(xs))/2, (min(ys)+max(ys))/2))  # normalized
    return centers

det = make_detector()
out = []
for r in tqdm(train.itertuples(index=False), total=len(train)):
    p = os.path.join(IMG_ROOT, r.path)
    img = cv2.imread(p)
    if img is None: continue
    H, W = img.shape[:2]

    # head center: release head bbox is in PIXELS -> normalize
    head_cx = ((r.hx_min + r.hx_max) / 2) / W
    head_cy = ((r.hy_min + r.hy_max) / 2) / H
    gaze_x, gaze_y = r.gaze_x, r.gaze_y   # already normalized

    centers = hand_centers(img, det)
    if not centers:
        out.append({'path': r.path, 'n_hands': 0,
                    'head_gaze': np.hypot(head_cx-gaze_x, head_cy-gaze_y),
                    'head_hand': np.nan, 'hand_gaze': np.nan, 'hand_closer': np.nan})
        continue

    # nearest hand TO THE HEAD
    d_head = [np.hypot(hx-head_cx, hy-head_cy) for hx,hy in centers]
    j = int(np.argmin(d_head))
    hand_cx, hand_cy = centers[j]

    head_hand = np.hypot(hand_cx-head_cx, hand_cy-head_cy)
    head_gaze = np.hypot(gaze_x-head_cx, gaze_y-head_cy)
    hand_gaze = np.hypot(gaze_x-hand_cx, gaze_y-hand_cy)

    out.append({'path': r.path, 'n_hands': len(centers),
                'head_hand': head_hand, 'head_gaze': head_gaze, 'hand_gaze': hand_gaze,
                'hand_closer': bool(head_hand < head_gaze)})

    if len(out) % 10000 == 0:
        pd.DataFrame(out).to_csv(OUT, index=False)
        print(f"[checkpoint] {len(out)}", flush=True)

det.close()
pd.DataFrame(out).to_csv(OUT, index=False)

df = pd.DataFrame(out)
wh = df[df['n_hands']>0]
print(f"\n=== RESULT (n with hand={len(wh)}) ===")
print(f"Hand closer to head than gaze target is: {100*wh['hand_closer'].mean():.1f}%")
print(f"median head->hand: {wh['head_hand'].median():.3f}")
print(f"median head->gaze: {wh['head_gaze'].median():.3f}")
print(f"DONE -> {OUT}")