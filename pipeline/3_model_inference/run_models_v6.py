"""v6 = official-preprocessing runner, for GWI folders and for GazeFollow-format job lists.
Usage (one process per group; GazeAnywhere and ViTGaze must not share a process):
  python run_models_v6.py <group> gwi <input folder> <output folder>   # condition subfolders of 750x600 PNGs, original names
  python run_models_v6.py <group> gf  <jobs.csv>     <output folder>   # columns: cond, path (GazeFollow test key), image_file
Groups: gazelle (baseline, nohand ep11, full ep14, randomctrl ep13) | gazelle_seed1 (needs SEED1_EPOCHS="full:E,nohand:E")
        | page | chong | vitgaze | sharingan | gazeanywhere
Changes vs run_models_v5 (official repos):
  chong       : 10%-expanded head box NOT clipped to the image (official dataset.py); the face crop black-pads outside.
  vitgaze     : head box expanded 10%, clipped (official data/gazefollow.py); input 518 + DARK read-out .
  sharingan   : official test protocol (src/datasets/gazefollow.py, num_people=-1): target box expand_bbox(k=0.1); context heads
                = all detected heads with score >= 0.5 and IoU <= 0.5 with the target; all boxes square_bbox'ed, cropped with int
                coords, normalised and clamped to [0,1]; target is the LAST head and its heatmap is used.
                Head detections: GazeFollow = the authors' released files (sharingan_data.tar.gz).
                GWI: target head only. Every GWI scene has one person, so this equals the official input with a perfect detector.
                (YOLO on GWI found only false heads: pictures, and the moved object itself, a confound. Not used.)
  gazeanywhere: plain appearance text, no 'appearance: ' prefix (current README / training data). GF: official Gaze-Co
                appearance where the benchmark has the person, else our Qwen description (prompt_source column).
  gazelle, page: unchanged (already official).
GF mode: images at native resolution; head box = test_preprocessed.json bbox (pixels). Heatmaps saved as float16; GazeAnywhere's
full-resolution heatmap is area-resized to 64x64 in GF mode (pooled by 5 in GWI mode, as v5).
Writes <out>/points_<tag>.csv (cond, image, pred_x, pred_y[, prompt_source]) and heatmaps_<tag>.npz. Refuses to overwrite."""
import os, sys, glob, json
GROUP, MODE, SRC_ARG, OUT_ARG = sys.argv[1:5]; ROOT = '.'
OUT = f'{ROOT}/{OUT_ARG}' if not OUT_ARG.startswith('/') else OUT_ARG
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from PIL import Image
device = 'cuda'; os.makedirs(OUT, exist_ok=True)
GF_HEADS = 'third_party/sharingan_data/GazeFollow-head'

if MODE == 'gwi':
    IN = f'{ROOT}/{SRC_ARG}'; GW, GH = 750, 600
    bbox = pd.read_csv('annotations/Bounding_boxes_out.csv').set_index('ImageFile')
    prompts = json.load(open(f'{ROOT}/qwen_appearance_gwi.json'))
    CONDS = sorted(d for d in os.listdir(IN) if os.path.isdir(f'{IN}/{d}') and d not in ('qa', 'review'))
    JOBS = []
    for c in CONDS:
        for n in sorted(os.listdir(f'{IN}/{c}')):
            if not n.endswith('.png'): continue
            b = bbox.loc[n]
            JOBS.append(dict(cond=c, key=n, file=f'{IN}/{c}/{n}', head=(b.HeadGaze_TopLeftX, b.HeadGaze_TopLeftY, b.HeadGaze_TopLeftX + b.HeadGaze_Width, b.HeadGaze_TopLeftY + b.HeadGaze_Height),
                             prompt=prompts[n], prompt_source='qwen_gwi', dets=f'{ROOT}/sharingan_heads_gwi/{os.path.basename(IN)}/{c}/{n}.npy'))
    def load(j): return Image.open(j['file']).convert('RGB').resize((GW, GH))
elif MODE == 'gf':
    jobs = pd.read_csv(SRC_ARG if SRC_ARG.startswith('/') else f'{ROOT}/{SRC_ARG}')
    ann = {d['path']: d for d in json.load(open(f'{ROOT}/splits/full/test_preprocessed.json'))}
    gc = {it['path'][0].split('/', 1)[1]: it['appearance'] for it in json.load(open(f'{ROOT}/gazeco_gazefollow_test.json'))}
    qw = json.load(open(f'{ROOT}/qwen_appearance_test.json'))
    JOBS = []
    for r in jobs.itertuples(index=False):
        hb = ann[r.path]['heads'][0]['bbox']
        src, pr = ('gazeco', gc[r.path]) if r.path in gc else (('qwen', qw[r.path]) if r.path in qw else ('none', None))
        JOBS.append(dict(cond=r.cond, key=r.path, file=r.image_file if r.image_file.startswith('/') else f'{ROOT}/{r.image_file}', head=tuple(hb),
                         prompt=pr, prompt_source=src, dets=f"{GF_HEADS}/{r.path[:-4]}-head-detections.npy"))
    def load(j): return Image.open(j['file']).convert('RGB')
else:
    raise SystemExit('mode must be gwi or gf')
print(f'{GROUP} [{MODE}]: {len(JOBS)} jobs', flush=True)

def argmax_pt(hm):
    hm = np.squeeze(np.asarray(hm)); hm = hm[0] if hm.ndim > 2 else hm
    r, c = divmod(int(np.argmax(hm)), hm.shape[1]); return (c + .5) / hm.shape[1], (r + .5) / hm.shape[0], hm
def pool(hm, k):
    hm = np.asarray(hm, np.float32); h, w = hm.shape[0] // k * k, hm.shape[1] // k * k
    return hm[:h, :w].reshape(h // k, k, w // k, k).mean((1, 3))
def run(tag, fn, extra=None):
    p = f'{OUT}/points_{tag}.csv'; ph = f'{OUT}/heatmaps_{tag}.npz'
    if os.path.exists(p) or os.path.exists(ph): raise SystemExit(f'{p} or heatmaps exist; refusing to overwrite')
    rows, HM = [], {}
    for i, j in enumerate(JOBS):
        out = fn(load(j), j); row = dict(cond=j['cond'], image=j['key'], pred_x=out[0], pred_y=out[1])
        if extra: row.update({k: j[k] for k in extra})
        rows.append(row)
        if len(out) > 2 and out[2] is not None: HM[f"{j['cond']}/{j['key']}"] = np.asarray(out[2], np.float16)
        if i % 200 == 0: print(f'  {tag} {i}/{len(JOBS)}', flush=True)
    pd.DataFrame(rows).to_csv(p, index=False); print(f'saved {p} ({len(rows)} rows)', flush=True)
    if HM: np.savez_compressed(ph, **HM); print(f'saved {ph} ({len(HM)} heatmaps)', flush=True)

import torch

def gazelle_runs(items):
    sys.path.insert(0, f'{ROOT}/gazelle_repo')
    from gazelle.model import get_gazelle_model
    for tag, ck in items:
        model, tf = get_gazelle_model('gazelle_dinov2_vitb14')
        model.load_gazelle_state_dict(torch.load(ck, map_location='cpu')); model = model.eval().to(device); print(tag, 'from', ck, flush=True)
        def f(img, j):
            W, H = img.size; x1, y1, x2, y2 = j['head']
            with torch.no_grad(): hm = model({'images': tf(img).unsqueeze(0).to(device), 'bboxes': [[(x1 / W, y1 / H, x2 / W, y2 / H)]]})['heatmap'][0][0].cpu().numpy()
            return argmax_pt(hm)
        run(tag, f); del model; torch.cuda.empty_cache()
def ckpt(cond, ep):
    c = sorted(glob.glob(f'{ROOT}/checkpoints/{cond}/*/epoch_{ep}.pt'), key=os.path.getmtime)
    if not c: raise SystemExit(f'no checkpoint {cond} epoch {ep}')
    return c[-1]

if GROUP == 'gazelle':   # validated epochs
    gazelle_runs([('gazelle_baseline', f'{ROOT}/gazelle_dinov2_vitb14.pt'), ('gazelle_nohand', ckpt('nohand', 11)),
                  ('gazelle_full', ckpt('full', 14)), ('gazelle_randomctrl', ckpt('randomctrl', 13))])
elif GROUP == 'gazelle_seed1':   # second training run; epochs = best GazeFollow test min L2 from its log (stock rule)
    ep = dict(kv.split(':') for kv in os.environ['SEED1_EPOCHS'].split(','))
    gazelle_runs([(f'gazelle_{c}_seed1', ckpt(f'{c}_seed1', int(e))) for c, e in ep.items()])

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
        def f(img, j):   # same as v5, with the image's own size
            W, H = img.size; x1, y1, x2, y2 = j['head']; hn = (x1 / W, y1 / H, x2 / W, y2 / H)
            px1, py1 = max(0, min(W - 1, int(round(hn[0] * W)))), max(0, min(H - 1, int(round(hn[1] * H))))
            px2, py2 = max(0, min(W, int(round(hn[2] * W)))), max(0, min(H, int(round(hn[3] * H))))
            with torch.inference_mode(): out = model(mv(proc(img, head_crops=[img.crop((px1, py1, px2, py2))], bboxes=[[hn]])))
            hm = out['heatmap'][0]; hm = hm.detach().float().cpu().numpy() if isinstance(hm, torch.Tensor) else hm
            return argmax_pt(hm)
        run(tag, f); del model; torch.cuda.empty_cache()

elif GROUP == 'chong':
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
    def f(img, j):   # official: expand 10%, no clipping; face crop pads black outside the image; head channel clips internally
        W, H = img.size; x_min, y_min, x_max, y_max = j['head']; k = 0.1
        x_min, y_min = x_min - k * abs(x_max - x_min), y_min - k * abs(y_max - y_min)
        x_max, y_max = x_max + k * abs(x_max - x_min), y_max + k * abs(y_max - y_min)
        hc = imutils.get_head_box_channel(x_min, y_min, x_max, y_max, W, H, resolution=R).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad(): hm, _, _ = cm(ctf(img).unsqueeze(0).to(device), hc, ctf(img.crop((x_min, y_min, x_max, y_max))).unsqueeze(0).to(device))
        return argmax_pt(hm.squeeze().cpu().numpy())
    run('chong', f)

elif GROUP == 'vitgaze':
    # the released checkpoint is the 518-px final model (paper: last epoch at 518; val.sh uses
    # configs/gazefollow_518.py) and the official eval passes --use_dark_inference. 518 + DARK reproduces the paper on GazeFollow
    # test exactly (AUC 0.949 / avg 0.105 / min 0.047); the earlier 434 + argmax runs gave 0.948 / 0.109 / 0.051
    # (kept as points_vitgaze_434argmax.csv / heatmaps_vitgaze_434argmax.npz). Point = DARK index / heatmap size (official).
    import vitgaze_utils as vu
    sys.path.insert(0, 'third_party/ViTGaze/tools')
    from utils import dark_inference
    # optional retrained checkpoint (ViTGaze retrains on full/nohand/randomctrl): VITGAZE_CKPT=<model_final.pth>
    # VITGAZE_TAG=vitgaze_<set> -> points_<tag>.csv. Unset = the released checkpoint and tag 'vitgaze' (unchanged behaviour).
    if os.environ.get('VITGAZE_CKPT'): vu.CKPT = os.environ['VITGAZE_CKPT']
    VTAG = os.environ.get('VITGAZE_TAG', 'vitgaze'); print(f'vitgaze checkpoint {vu.CKPT} -> tag {VTAG}', flush=True)
    vu.INPUT_SIZE = 518; model = vu.load_model(device)
    def f(img, j):   # official data/gazefollow.py: expand 10%, clip to [0, W-1] x [0, H-1]
        W, H = img.size; x_min, y_min, x_max, y_max = j['head']; k = 0.1
        x_min = max(x_min - k * abs(x_max - x_min), 0); y_min = max(y_min - k * abs(y_max - y_min), 0)
        x_max = min(x_max + k * abs(x_max - x_min), W - 1); y_max = min(y_max + k * abs(y_max - y_min), H - 1)
        hm = vu.predict(model, img, (x_min, y_min, x_max, y_max), device)[0]; h, w = hm.shape
        px, py = dark_inference(hm.copy()); return px / w, py / h, hm
    run(VTAG, f)

elif GROUP == 'sharingan':
    from sharingan_utils import load_model, IMG_MEAN, IMG_STD, square_bbox, spatial_argmax2d
    from src.utils.common import expand_bbox
    from torchvision.ops import box_iou
    import torchvision.transforms.functional as TF
    model = load_model(torch.device('cuda')); nctx = []
    def f(img, j):   # official src/datasets/gazefollow.py, test split (num_people=-1, head_thr=0.5)
        iw, ih = img.size
        tgt = expand_bbox(torch.tensor([j['head']], dtype=torch.float32), iw, ih, k=0.1)
        ctx = torch.zeros((0, 4))
        if MODE == 'gf':   # official: context heads from the authors' detections
            if not os.path.exists(j['dets']): raise SystemExit(f"missing head detections {j['dets']}")
            d = np.load(j['dets'])
            if len(d) > 0:
                sc = torch.tensor(d[:, -1]); ctx = torch.tensor(d[(sc >= 0.5).tolist(), :-1], dtype=torch.float32).reshape(-1, 4)
                if len(ctx): ctx = ctx[box_iou(ctx, tgt).flatten() <= 0.5]
        # GWI: every scene has exactly one person (the gazer), so the official input with a perfect detector is the target head
        # alone. YOLO on GWI found only false heads (background pictures in scenes 2/11/23, and the moved apple/hand itself at
        # some placements, a confound), so no context heads are used on GWI.
        nctx.append(len(ctx))
        hb = square_bbox(torch.cat([ctx, tgt], 0).float(), iw, ih)
        heads = torch.stack([TF.normalize(TF.resize(TF.to_tensor(img.crop(b.int().tolist())), (224, 224)), mean=IMG_MEAN, std=IMG_STD) for b in hb])
        hbn = torch.clamp(hb / torch.tensor([iw, ih, iw, ih], dtype=torch.float), 0.0, 1.0)
        it = TF.normalize(TF.resize(TF.to_tensor(img), (224, 224)), mean=IMG_MEAN, std=IMG_STD)
        smp = {'image': it.unsqueeze(0).to(device), 'heads': heads.unsqueeze(0).to(device), 'head_bboxes': hbn.unsqueeze(0).to(device)}
        with torch.no_grad(): _, hms, _ = model(smp)
        hm = hms[0, -1].cpu(); x, y = spatial_argmax2d(hm.unsqueeze(0), normalize=True)[0].tolist(); return x, y, hm.numpy()
    run('sharingan', f); print('context heads per image: mean', round(float(np.mean(nctx)), 2), '| images with >= 1:', int(np.sum(np.array(nctx) > 0)), flush=True)

elif GROUP == 'gazeanywhere':
    import cv2   # only here: the gazelle env has no OpenCV
    from gazeanywhere_utils import load_model, predict
    model, proc = load_model(device)
    def f(img, j):   # plain appearance text (no 'appearance: ' prefix)
        if j['prompt'] is None: return np.nan, np.nan, None
        W, H = img.size; r = predict(model, proc, img, j['prompt'], device); hm = np.squeeze(np.asarray(r['heatmap'], np.float32))
        hm = pool(hm, 5) if MODE == 'gwi' else cv2.resize(hm, (64, 64), interpolation=cv2.INTER_AREA)
        return r['gaze'][0] / W, r['gaze'][1] / H, hm
    run('gazeanywhere', f, extra=['prompt_source'])
else:
    raise SystemExit(f'unknown group {GROUP}')
