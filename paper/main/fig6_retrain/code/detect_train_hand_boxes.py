"""Re-run of handbias_full.py (earlier version of this script) with the hand boxes saved.

Same detector settings, image list, box rule and on_hand/dist definitions as the original;
the only additions are the boxes themselves (normalized x0,y0,x1,y1) and parallel workers.
Output: train_hand_boxes.csv in this folder (a new file; the original CSV is untouched).
"""
import json, os, sys
from multiprocessing import Pool
import cv2
import numpy as np
import pandas as pd

DATA_DIR = 'data/gazefollow'
MODEL_PATH = 'third_party/mediapipe/hand_landmarker.task'
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(OUT_DIR, 'train_hand_boxes.csv')
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 24

_det = None

def init():
    global _det
    cv2.setNumThreads(1)
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    opts = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH), num_hands=4,
        min_hand_detection_confidence=0.3, running_mode=vision.RunningMode.IMAGE)
    _det = vision.HandLandmarker.create_from_options(opts)

def work(r):
    import mediapipe as mp
    path, gx, gy, hw, hh = r
    img = cv2.imread(os.path.join(DATA_DIR, path))
    if img is None:
        return None
    h, w = img.shape[:2]
    res = _det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                               data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    boxes = []
    for lms in (res.hand_landmarks or []):
        xs = [l.x for l in lms]; ys = [l.y for l in lms]; pad = 0.02
        boxes.append((max(0, min(xs) - pad), max(0, min(ys) - pad),
                      min(1, max(xs) + pad), min(1, max(ys) + pad)))
    on = any(b[0] <= gx <= b[2] and b[1] <= gy <= b[3] for b in boxes)
    d = min((np.hypot(max(b[0] - gx, 0, gx - b[2]), max(b[1] - gy, 0, gy - b[3])) for b in boxes),
            default=np.nan)
    hd = np.hypot(hw, hh)
    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
    return {'path': path, 'img_w': w, 'img_h': h, 'n_hands': len(boxes), 'on_hand': on,
            'dist': d, 'dist_headnorm': d / hd if hd > 0 else np.nan,
            'box_area_mean': np.mean(areas) if areas else np.nan,
            'box_area_sum': float(np.sum(areas)),
            'boxes': json.dumps([[round(v, 6) for v in b] for b in boxes])}

if __name__ == '__main__':
    if os.path.exists(OUT_CSV):
        sys.exit(f'{OUT_CSV} exists; refusing to overwrite')
    cols = ['path', 'index', 'head_x', 'head_y', 'head_w', 'head_h',
            'eye_x', 'eye_y', 'gaze_x', 'gaze_y', 'meta0', 'meta1']
    t = pd.read_csv(f'{DATA_DIR}/train_annotations.txt', header=None, names=cols)
    c = t['path'].value_counts()
    t = t[t['path'].isin(set(c[c == 1].index))].reset_index(drop=True)
    print(f'Single-person annotations: {len(t)}; workers: {N_WORKERS}', flush=True)
    rows = list(zip(t.path, t.gaze_x, t.gaze_y, t.head_w, t.head_h))
    out = []
    with Pool(N_WORKERS, initializer=init) as pool:
        for i, o in enumerate(pool.imap(work, rows, chunksize=64)):
            if o is not None:
                out.append(o)
            if (i + 1) % 10000 == 0:
                print(f'{i + 1}/{len(rows)}', flush=True)
    pd.DataFrame(out).to_csv(OUT_CSV, index=False)
    print(f'DONE. Saved {len(out)} rows to {OUT_CSV}', flush=True)
