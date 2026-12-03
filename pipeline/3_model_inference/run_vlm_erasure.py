"""Qwen3-VL-8B / InternVL3-8B on the erasure set (gwi_erasure_v3/{original, repaste, erased}, 52 images each, 750x600):
  coords    point prompt with the head box given as numbers (0-1000), no drawing; same text as run_vlm_prompts.py 'coords'
  word      "In one word, where is the person in the image looking at?"        (user's free-text prompt; no person cue)
  sentence  "In one sentence, where is the person in the image looking at?"    (user's free-text prompt; no person cue)
All in one vLLM batch per model, temperature 0. Point parsing as run_vlm_prompts.py (two numbers -> those; more -> last pair).
Usage: python run_vlm_erasure.py qwen|internvl  -> results_v5/vlm_erasure/responses_<model>.csv"""
import os, sys, re, numpy as np, pandas as pd
from PIL import Image
MODEL = sys.argv[1]; W, H = 750, 600; OUT = 'results_v5/vlm_erasure'; os.makedirs(OUT, exist_ok=True)
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
bb = pd.read_csv('annotations/Bounding_boxes_out.csv').set_index('ImageFile')
JOBS = [(c, n) for c in ('original', 'repaste', 'erased') for n in sorted(os.listdir(f'gwi_erasure_v3/{c}')) if n.endswith('.png')]
TAIL = ("Answer with ONLY two integers separated by a comma: x,y, normalized to a 0-1000 scale "
        "(0,0 = top-left corner, 1000,1000 = bottom-right corner), regardless of actual image pixel size.")
if MODEL == 'internvl': TAIL += " End your response with the coordinates in the exact form x,y and nothing after them."
TEXT = {'word': "In one word, where is the person in the image looking at?", 'sentence': "In one sentence, where is the person in the image looking at?"}
def msg(style, c, n):
    img = Image.open(f'gwi_erasure_v3/{c}/{n}').convert('RGB').resize((W, H))
    if style == 'coords':
        b = bb.loc[n]; bx = [int(round(v)) for v in (b.HeadGaze_TopLeftX / W * 1000, b.HeadGaze_TopLeftY / H * 1000,
                                                       (b.HeadGaze_TopLeftX + b.HeadGaze_Width) / W * 1000, (b.HeadGaze_TopLeftY + b.HeadGaze_Height) / H * 1000)]
        q = (f"The person whose head is inside the bounding box [{bx[0]}, {bx[1]}, {bx[2]}, {bx[3]}] (coordinates on a 0-1000 scale) "
             "is looking at something in this image. Where are they looking? " + TAIL)
    else: q = TEXT[style]
    return [{'role': 'user', 'content': [{'type': 'image_pil', 'image_pil': img}, {'type': 'text', 'text': q}]}]
items = [(s, c, n) for s in ('coords', 'word', 'sentence') for c, n in JOBS]
from vllm import LLM, SamplingParams
mid, util = (('Qwen/Qwen3-VL-8B-Instruct', .28) if MODEL == 'qwen' else ('OpenGVLab/InternVL3-8B', .3))
llm = LLM(model=mid, download_dir='hf_cache', dtype='bfloat16', trust_remote_code=True,
          gpu_memory_utilization=util, limit_mm_per_prompt={'image': 1}, max_model_len=8192)
maxtok = {'coords': 30 if MODEL == 'qwen' else 80, 'word': 10, 'sentence': 80}
outs = []
for s in ('coords', 'word', 'sentence'):   # separate calls: max_tokens differs per style
    sub = [it for it in items if it[0] == s]
    outs += list(zip(sub, llm.chat([msg(*it) for it in sub], sampling_params=SamplingParams(temperature=0.0, max_tokens=maxtok[s]))))
num = re.compile(r'-?\d+(?:\.\d+)?'); rows = []
for (s, c, n), o in outs:
    t = o.outputs[0].text.strip(); v = num.findall(t) if s == 'coords' else []; pk = v[-2:] if len(v) >= 2 else None
    rows.append(dict(style=s, cond=c, image=n, scene=n.split('image')[0], condition='present' if 'image1' in n else 'absent',
                     pred_x=float(pk[0]) / 1000 if pk else np.nan, pred_y=float(pk[1]) / 1000 if pk else np.nan, response=t))
p = f'{OUT}/responses_{MODEL}.csv'
if os.path.exists(p): raise SystemExit(f'{p} exists')
pd.DataFrame(rows).to_csv(p, index=False); print('saved', p, len(rows))
