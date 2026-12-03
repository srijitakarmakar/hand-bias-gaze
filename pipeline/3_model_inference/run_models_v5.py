"""v5 = v4 + heatmaps. Usage: python run_models_v5.py <group> <input folder> <output folder>
Run one model group on every condition folder of the input folder (images named by their ORIGINAL name, so the
head box comes from Bounding_boxes_out.csv as in all earlier runs). Model loading, checkpoints, prompts and
parsing are copied from extract_points_*.py / gwi_swap_bias_qwen.py so results are comparable.

Usage (each group in its own env, one process per group -- GazeAnywhere and ViTGaze must not share a process):
  gazelle env:    python run_models_v4.py gazelle_chong
  page venv:      python run_models_v4.py page
  qwen:   python run_models_v4.py gazeanywhere | vitgaze | qwen | internvl
  sharingan env:  python run_models_v4.py sharingan
Writes results_v4/points_<model>.csv (cond, image, pred_x, pred_y[, raw]). Refuses to overwrite."""
import os, sys, glob
GROUP = sys.argv[1]; ROOT = '.'; IN = f'{ROOT}/{sys.argv[2]}'; OUT = f'{ROOT}/{sys.argv[3]}'
if GROUP in ('qwen', 'internvl'): os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
W, H = 750, 600; device = 'cuda'
bbox = pd.read_csv('annotations/Bounding_boxes_out.csv').set_index('ImageFile')
CONDS = sorted(d for d in os.listdir(IN) if os.path.isdir(f'{IN}/{d}') and d not in ('qa', 'review'))   # skip QA / review sheets
JOBS = [(c, n) for c in CONDS for n in sorted(os.listdir(f'{IN}/{c}')) if n.endswith('.png')]
os.makedirs(OUT, exist_ok=True)
print(f'{GROUP}: {len(JOBS)} images in {len(CONDS)} conditions', flush=True)

def load(c, n): return Image.open(f'{IN}/{c}/{n}').convert('RGB').resize((W, H))
def head_px(n):
    b = bbox.loc[n]; return (b.HeadGaze_TopLeftX, b.HeadGaze_TopLeftY, b.HeadGaze_TopLeftX + b.HeadGaze_Width, b.HeadGaze_TopLeftY + b.HeadGaze_Height)
def argmax_pt(hm):
    hm = np.squeeze(np.asarray(hm)); hm = hm[0] if hm.ndim > 2 else hm
    r, c = divmod(int(np.argmax(hm)), hm.shape[1]); return (c + .5) / hm.shape[1], (r + .5) / hm.shape[0], hm
def save(tag, rows):
    p = f'{OUT}/points_{tag}.csv'
    if os.path.exists(p): raise SystemExit(f'{p} exists; refusing to overwrite')
    pd.DataFrame(rows).to_csv(p, index=False); print(f'saved {p} ({len(rows)} rows)', flush=True)
HM = {}
def pool(hm, k):
    hm = np.asarray(hm, np.float32); h, w = hm.shape[0] // k * k, hm.shape[1] // k * k
    return hm[:h, :w].reshape(h // k, k, w // k, k).mean((1, 3))
def run(tag, fn):
    rows = []; HM.clear()
    for i, (c, n) in enumerate(JOBS):
        out = fn(load(c, n), n); rows.append(dict(cond=c, image=n, pred_x=out[0], pred_y=out[1]))
        if len(out) > 2 and out[2] is not None: HM[f'{c}/{n}'] = np.asarray(out[2], np.float16)
        if i % 100 == 0: print(f'  {tag} {i}/{len(JOBS)}', flush=True)
    save(tag, rows)
    if HM:
        p = f'{OUT}/heatmaps_{tag}.npz'
        if os.path.exists(p): raise SystemExit(f'{p} exists')
        np.savez_compressed(p, **HM); print(f'saved {p} ({len(HM)} heatmaps, shape {next(iter(HM.values())).shape})', flush=True)

import torch
if GROUP == 'gazelle_chong':
    sys.path.insert(0, f'{ROOT}/gazelle_repo')
    from gazelle.model import get_gazelle_model
    BEST_NOHAND = 11   # validated epoch
    for tag in ('gazelle_baseline', 'gazelle_nohand'):
        model, tf = get_gazelle_model('gazelle_dinov2_vitb14')
        ck = f'{ROOT}/gazelle_dinov2_vitb14.pt' if tag == 'gazelle_baseline' else sorted(glob.glob(f'{ROOT}/checkpoints/nohand/*/epoch_{BEST_NOHAND}.pt'), key=os.path.getmtime)[-1]
        model.load_gazelle_state_dict(torch.load(ck, map_location='cpu')); model = model.eval().to(device); print(tag, 'from', ck, flush=True)
        def f(img, n):
            x1, y1, x2, y2 = head_px(n)
            with torch.no_grad(): hm = model({'images': tf(img).unsqueeze(0).to(device), 'bboxes': [[(x1 / W, y1 / H, x2 / W, y2 / H)]]})['heatmap'][0][0].cpu().numpy()
            return argmax_pt(hm)
        run(tag, f); del model; torch.cuda.empty_cache()
    # Chong CNN (same shim and preprocessing as extract_points_gwi_gazelle_chong.py)
    sys.path.insert(0, 'third_party/attention-target-detection')
    import scipy.misc as _sm
    def _imresize(arr, size, interp='bilinear', mode=None):
        if hasattr(arr, 'detach'): arr = arr.detach().cpu().numpy()
        rs = {'bilinear': Image.BILINEAR, 'nearest': Image.NEAREST, 'bicubic': Image.BICUBIC}.get(interp, Image.BILINEAR)
        return np.array(Image.fromarray(np.asarray(arr, np.float32), mode='F').resize((int(size[1]), int(size[0])), resample=rs), np.float32)
    _sm.imresize = _imresize
    from torchvision import transforms
    cwd = os.getcwd(); os.chdir('third_party/attention-target-detection')
    from model import ModelSpatial
    from utils import imutils
    import config as cc
    R = cc.input_resolution
    ctf = transforms.Compose([transforms.Resize((R, R)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    cm = ModelSpatial(); sd = cm.state_dict(); sd.update(torch.load('checkpoints/model_gazefollow.pt', map_location='cpu', weights_only=False)['model'])
    cm.load_state_dict(sd); cm = cm.to(device); cm.train(False); os.chdir(cwd)
    def f(img, n):
        x_min, y_min, x_max, y_max = head_px(n); k = 0.1
        x_min = max(0, x_min - k * abs(x_max - x_min)); y_min = max(0, y_min - k * abs(y_max - y_min))
        x_max = min(W, x_max + k * abs(x_max - x_min)); y_max = min(H, y_max + k * abs(y_max - y_min))
        hc = imutils.get_head_box_channel(x_min, y_min, x_max, y_max, W, H, resolution=R).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad(): hm, _, _ = cm(ctf(img).unsqueeze(0).to(device), hc, ctf(img.crop((x_min, y_min, x_max, y_max))).unsqueeze(0).to(device))
        return argmax_pt(hm.squeeze().cpu().numpy())
    run('chong', f)

elif GROUP == 'gazelle_ckpts':   # our own GazeLLE retrains (stock train_gazefollow.py): all images / random images removed
    sys.path.insert(0, f'{ROOT}/gazelle_repo')
    from gazelle.model import get_gazelle_model
    BEST = {'full': 14, 'randomctrl': 13}   # best GazeFollow min-L2 epoch (wandb logs); nohand = 11 in the group above
    for cond, ep in BEST.items():
        tag = f'gazelle_{cond}'
        model, tf = get_gazelle_model('gazelle_dinov2_vitb14')
        ck = sorted(glob.glob(f'{ROOT}/checkpoints/{cond}/*/epoch_{ep}.pt'), key=os.path.getmtime)[-1]
        model.load_gazelle_state_dict(torch.load(ck, map_location='cpu')); model = model.eval().to(device); print(tag, 'from', ck, flush=True)
        def f(img, n):
            x1, y1, x2, y2 = head_px(n)
            with torch.no_grad(): hm = model({'images': tf(img).unsqueeze(0).to(device), 'bboxes': [[(x1 / W, y1 / H, x2 / W, y2 / H)]]})['heatmap'][0][0].cpu().numpy()
            return argmax_pt(hm)
        run(tag, f); del model; torch.cuda.empty_cache()
elif GROUP == 'page':
    import contextlib, io
    from transformers import AutoModel, AutoImageProcessor
    from transformers.utils import logging as hl; hl.set_verbosity_error()
    def mv(o):
        if isinstance(o, torch.Tensor): return o.to(device)
        if isinstance(o, dict): return {k: mv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return type(o)(mv(v) for v in o)
        return o
    for tag, path in (('page_vitb', 'page-vitb'), ('page_vits', 'page-vits'), ('page_vithplus', 'page-vithplus')):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            model = AutoModel.from_pretrained(f'third_party/PAGE/checkpoints/{path}', trust_remote_code=True).eval().to(device)
            proc = AutoImageProcessor.from_pretrained(f'third_party/PAGE/checkpoints/{path}', trust_remote_code=True)
        def f(img, n):
            x1, y1, x2, y2 = head_px(n); hn = (x1 / W, y1 / H, x2 / W, y2 / H)
            px1, py1 = max(0, min(W - 1, int(round(hn[0] * W)))), max(0, min(H - 1, int(round(hn[1] * H))))
            px2, py2 = max(0, min(W, int(round(hn[2] * W)))), max(0, min(H, int(round(hn[3] * H))))
            with torch.inference_mode(): out = model(mv(proc(img, head_crops=[img.crop((px1, py1, px2, py2))], bboxes=[[hn]])))
            hm = out['heatmap'][0]; hm = hm.detach().float().cpu().numpy() if isinstance(hm, torch.Tensor) else hm
            return argmax_pt(hm)
        run(tag, f); del model; torch.cuda.empty_cache()

elif GROUP == 'gazeanywhere':
    import json
    from gazeanywhere_utils import load_model, predict
    prompts = json.load(open(f'{ROOT}/qwen_appearance_gwi.json')); model, proc = load_model(device)
    def f(img, n):
        r = predict(model, proc, img, 'appearance: ' + prompts[n], device); return r['gaze'][0] / W, r['gaze'][1] / H, pool(np.squeeze(np.asarray(r['heatmap'])), 5)
    run('gazeanywhere', f)

elif GROUP == 'vitgaze':
    from vitgaze_utils import load_model, predict
    model = load_model(device)
    run('vitgaze', lambda img, n: argmax_pt(predict(model, img, head_px(n), device)[0]))

elif GROUP == 'sharingan':
    from sharingan_utils import load_model, IMG_MEAN, IMG_STD, square_bbox, spatial_argmax2d
    import torchvision.transforms.functional as TF
    model = load_model(torch.device('cuda'))
    def f(img, n):   # body copied from sharingan_utils.predict, plus the heatmap
        iw, ih = img.size; t = square_bbox(torch.tensor([head_px(n)], dtype=torch.float32), iw, ih)
        hc = TF.normalize(TF.resize(TF.to_tensor(img.crop(t[0].numpy())), (224, 224)).unsqueeze(0), mean=IMG_MEAN, std=IMG_STD)
        it = TF.normalize(TF.resize(TF.to_tensor(img), (224, 224)), mean=IMG_MEAN, std=IMG_STD)
        smp = {'image': it.unsqueeze(0).to(device), 'heads': hc.unsqueeze(0).to(device), 'head_bboxes': (t / torch.tensor([iw, ih, iw, ih], dtype=torch.float32)).unsqueeze(0).to(device)}
        with torch.no_grad(): _, hms, _ = model(smp); hms = hms.squeeze(0).cpu()
        x, y = spatial_argmax2d(hms, normalize=True)[0].tolist(); return x, y, hms[0].numpy()
    run('sharingan', f)

elif GROUP in ('qwen', 'internvl'):
    import re
    from vllm import LLM, SamplingParams
    nums = re.compile(r'-?\d+(?:\.\d+)?')
    BASE = ("The person in the red box is looking at something in this image. Where are they looking? "
            "Answer with ONLY two integers separated by a comma: x,y, normalized to a 0-1000 scale "
            "(0,0 = top-left corner, 1000,1000 = bottom-right corner), regardless of actual image pixel size.")
    if GROUP == 'qwen':   # gwi_swap_bias_qwen.py: first number pair
        mid, prompt, util, maxtok, pick = 'Qwen/Qwen3-VL-8B-Instruct', BASE, 0.28, 30, lambda v: v[:2]
    else:                 # extract_points_internvl.py: extra sentence, last number pair
        mid, prompt, util, maxtok, pick = 'OpenGVLab/InternVL3-8B', BASE + " End your response with the coordinates in the exact form x,y and nothing after them.", 0.3, 80, lambda v: v[-2:]
    msgs = []
    for c, n in JOBS:
        im = load(c, n); ImageDraw.Draw(im).rectangle(list(head_px(n)), outline='red', width=3)
        msgs.append([{'role': 'user', 'content': [{'type': 'image_pil', 'image_pil': im}, {'type': 'text', 'text': prompt}]}])
    llm = LLM(model=mid, download_dir='hf_cache', dtype='bfloat16', trust_remote_code=True,
              gpu_memory_utilization=util, limit_mm_per_prompt={'image': 1}, max_model_len=8192)
    outs = llm.chat(msgs, sampling_params=SamplingParams(temperature=0.0, max_tokens=maxtok))
    rows = []
    for (c, n), o in zip(JOBS, outs):
        t = o.outputs[0].text.strip(); v = nums.findall(t)
        x, y = (float(pick(v)[0]) / 1000, float(pick(v)[1]) / 1000) if len(v) >= 2 else (np.nan, np.nan)
        rows.append(dict(cond=c, image=n, pred_x=x, pred_y=y, raw=t))
    save(GROUP, rows)
else:
    raise SystemExit(f'unknown group {GROUP}')
