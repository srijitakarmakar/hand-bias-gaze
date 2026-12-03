"""
Generate GazeAnywhere-style "appearance" text prompts with Qwen3-VL for:
  1. all 2244 GazeFollow test images with hands (same set as fig1c_qwen.py)
  2. all 52 GWI base images (my_26_pairs originals -- one caption per
     scene+image, reused across all hand/object-swap variants of that
     scene since only the hand/object region changes, not the person)

Mirrors the appearance style used in the official Gaze-Co Benchmark
(e.g. "short brown hair, wearing a plaid shirt and red pants man"):
descriptive clauses ending in a person noun, no "a/an" articles.

Uses vLLM for batched throughput, same settings as fig1c_qwen.py.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
import glob, json
import pandas as pd
from PIL import Image, ImageDraw
from vllm import LLM, SamplingParams

SRC = 'splits/full'
HANDS = 'testset_hands.csv'
TEST_JSON = f'{SRC}/test_preprocessed.json'
GWI_DIR = 'data/gwi_originals'
BBOX = 'annotations/Bounding_boxes_out.csv'
IMG_W, IMG_H = 750, 600
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
CACHE = "hf_cache"

OUT_TEST = 'qwen_appearance_test.json'
OUT_GWI = 'qwen_appearance_gwi.json'

PROMPT = (
    "Look only at the person inside the red box. Describe their visible appearance "
    "in one short phrase: hair, clothing/colors, and any accessories, ending with a "
    "person noun (man/woman/boy/girl/person). Do not mention anything outside the box, "
    "do not use articles like 'a' or 'the', do not describe actions or gaze direction. "
    "Example style: 'short brown hair, wearing a plaid shirt and red pants man'. "
    "Answer with ONLY the descriptive phrase, nothing else."
)


def mark(img, box_px, width_frac=0.004):
    marked = img.copy()
    draw = ImageDraw.Draw(marked)
    w = max(2, int(width_frac * max(img.size)))
    draw.rectangle(box_px, outline='red', width=w)
    return marked


items = []  # (key, messages)

# --- test set ---
h = pd.read_csv(HANDS)
h = h[h['n_hands'] > 0].reset_index(drop=True)
jd = {d['path']: d for d in json.load(open(TEST_JSON))}
for r in h.itertuples(index=False):
    head = jd[r.path]['heads'][0]
    x1, y1, x2, y2 = head['bbox_norm']
    img = Image.open(os.path.join(SRC, r.path)).convert('RGB')
    W, H = img.size
    box_px = (x1 * W, y1 * H, x2 * W, y2 * H)
    marked = mark(img, box_px)
    messages = [{"role": "user", "content": [{"type": "image_pil", "image_pil": marked}, {"type": "text", "text": PROMPT}]}]
    items.append(('test:' + r.path, messages))
print(f"test-set items: {len(h)}", flush=True)

# --- GWI base images ---
bbox = pd.read_csv(BBOX).set_index('ImageFile')
gwi_names = [os.path.basename(p) for p in sorted(glob.glob(f'{GWI_DIR}/*.png'))]
for name in gwi_names:
    if name not in bbox.index:
        continue
    b = bbox.loc[name]
    x0 = b['HeadGaze_TopLeftX']; y0 = b['HeadGaze_TopLeftY']
    x1 = x0 + b['HeadGaze_Width']; y1 = y0 + b['HeadGaze_Height']
    img = Image.open(os.path.join(GWI_DIR, name)).convert('RGB').resize((IMG_W, IMG_H))
    marked = mark(img, (x0, y0, x1, y1))
    messages = [{"role": "user", "content": [{"type": "image_pil", "image_pil": marked}, {"type": "text", "text": PROMPT}]}]
    items.append(('gwi:' + name, messages))
print(f"GWI items: {len(gwi_names)}", flush=True)

print("loading Qwen3-VL via vLLM...", flush=True)
llm = LLM(model=MODEL_ID, download_dir=CACHE, dtype="bfloat16",
          gpu_memory_utilization=0.28, limit_mm_per_prompt={"image": 1},
          max_model_len=8192)
sampling = SamplingParams(temperature=0.0, max_tokens=40)

print(f"running batched inference on {len(items)} images...", flush=True)
all_messages = [it[1] for it in items]
outputs = llm.chat(all_messages, sampling_params=sampling)
print(f"got {len(outputs)} outputs", flush=True)

test_captions = {}
gwi_captions = {}
for (key, _), out in zip(items, outputs):
    text = out.outputs[0].text.strip().strip('"').strip("'")
    kind, name = key.split(':', 1)
    if kind == 'test':
        test_captions[name] = text
    else:
        gwi_captions[name] = text

json.dump(test_captions, open(OUT_TEST, 'w'), indent=1)
json.dump(gwi_captions, open(OUT_GWI, 'w'), indent=1)
print(f"saved {OUT_TEST} ({len(test_captions)} captions)")
print(f"saved {OUT_GWI} ({len(gwi_captions)} captions)")
print("\nsample test captions:")
for p in list(test_captions)[:5]:
    print(f"  {p}: {test_captions[p]}")
print("\nsample GWI captions:")
for n in list(gwi_captions)[:5]:
    print(f"  {n}: {gwi_captions[n]}")
