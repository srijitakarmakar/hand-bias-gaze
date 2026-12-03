"""Step 3: run a gaze target estimation model on the three versions of every usable image (your model's environment).

The model is given by an adapter file that defines

    def load(device):           # called once
        ...
        return predict

    def predict(image, head_box):
        # image: PIL RGB image; head_box: (x0, y0, x1, y1) normalized to [0, 1]
        # returns a 2D numpy array: the model's heatmap over the whole image (any resolution, higher = more likely)

See adapters/gazelle.py. Only PIL, numpy and pandas are used here, so any environment that runs the model will do.
The predicted point is the center of the highest-valued heatmap cell (the rule used for every model in the paper).

Outputs (in --out, which must not exist yet): predictions.csv (version, item, pred_x, pred_y; normalized) and
heatmaps.npz (key "<version>/<item>", float16).
"""
import argparse, importlib.util, os
import numpy as np, pandas as pd
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--edits', required=True, help='output folder of make_edits.py'); ap.add_argument('--adapter', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--device', default='cuda')
a = ap.parse_args()
if os.path.exists(a.out): raise SystemExit(f'{a.out} exists; choose a new folder')
spec = importlib.util.spec_from_file_location('adapter', a.adapter); ad = importlib.util.module_from_spec(spec); spec.loader.exec_module(ad)
predict = ad.load(a.device)

M = pd.read_csv(f'{a.edits}/manifest.csv'); M = M[M.usable]
rows, HM = [], {}
for n, r in enumerate(M.itertuples(index=False)):
    hb = (r.head_x0 / r.W, r.head_y0 / r.H, r.head_x1 / r.W, r.head_y1 / r.H)
    for v in ('original', 'repaste', 'erased'):
        hm = np.asarray(predict(Image.open(f'{a.edits}/images/{v}/{r.file}').convert('RGB'), hb), np.float32)
        i, j = divmod(int(np.argmax(hm)), hm.shape[1])
        rows.append(dict(version=v, item=r.item, pred_x=(j + .5) / hm.shape[1], pred_y=(i + .5) / hm.shape[0]))
        HM[f'{v}/{r.item}'] = hm.astype(np.float16)
    if n % 200 == 0: print(f'{n}/{len(M)}', flush=True)
os.makedirs(a.out)
pd.DataFrame(rows).to_csv(f'{a.out}/predictions.csv', index=False); np.savez_compressed(f'{a.out}/heatmaps.npz', **HM)
print(f'saved {len(rows)} predictions to {a.out}')
