"""GazeAnywhere native 64x64 heatmaps + cell-centre points (main-paper rule: point = (argmax index + 0.5) / 64,
the same rule as every other model). Same inputs as run_models_v6.py gazeanywhere (plain appearance prompt, GWI 750x600).
Usage: python gazeanywhere_native_centre.py <GWI input folder> <output folder>
Writes <out>/points_gazeanywhere_centre.csv and <out>/heatmaps_gazeanywhere_native.npz. Refuses to overwrite."""
import os, sys, json, numpy as np, pandas as pd, torch
from PIL import Image
ROOT = '.'; sys.path.insert(0, ROOT)
from gazeanywhere_utils import load_model
IN, OUT = f'{ROOT}/{sys.argv[1]}', f'{ROOT}/{sys.argv[2]}'; os.makedirs(OUT, exist_ok=True)
P, Z = f'{OUT}/points_gazeanywhere_centre.csv', f'{OUT}/heatmaps_gazeanywhere_native.npz'
if os.path.exists(P) or os.path.exists(Z): raise SystemExit('exists; refusing to overwrite')
prompts = json.load(open(f'{ROOT}/qwen_appearance_gwi.json')); model, proc = load_model('cuda')
rows, HM = [], {}
for c in sorted(d for d in os.listdir(IN) if os.path.isdir(f'{IN}/{d}') and d not in ('qa', 'review')):
    for n in sorted(f for f in os.listdir(f'{IN}/{c}') if f.endswith('.png')):
        img = Image.open(f'{IN}/{c}/{n}').convert('RGB').resize((750, 600))
        inp = proc(images=img, text=prompts[n], return_tensors='pt'); inp = {k: v.to('cuda') if hasattr(v, 'to') else v for k, v in inp.items()}
        with torch.no_grad(): out = model(**inp)
        hm = (out.heatmaps if hasattr(out, 'heatmaps') else out[0])[0, 0].float().cpu().numpy(); i, j = divmod(int(hm.argmax()), hm.shape[1])
        rows.append(dict(cond=c, image=n, pred_x=(j + .5) / hm.shape[1], pred_y=(i + .5) / hm.shape[0])); HM[f'{c}/{n}'] = hm.astype(np.float16)
pd.DataFrame(rows).to_csv(P, index=False); np.savez_compressed(Z, **HM); print('saved', P, len(rows), 'heatmap', hm.shape)
