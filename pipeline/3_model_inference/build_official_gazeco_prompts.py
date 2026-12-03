"""
Build the official Gaze-Co Benchmark appearance-prompt lookup for the
GazeFollow test images, restricted to the 1537 (of our 2244 hand-filtered)
paths that are actually present in IrohXu/Gaze-Co-Benchmark's
gazefollow_test.json, verified to share the exact same head bbox_norm
(0 mismatches) as our own splits/full/test_preprocessed.json.
"""
import json
import pandas as pd

HANDS = 'testset_hands.csv'
GAZECO = 'gazeco_gazefollow_test.json'
TEST_JSON = 'splits/full/test_preprocessed.json'
OUT = 'official_appearance_test.json'

h = pd.read_csv(HANDS)
h = h[h['n_hands'] > 0].reset_index(drop=True)

jd = {d['path']: d for d in json.load(open(TEST_JSON))}
gc = json.load(open(GAZECO))
gc_by_path = {item['path'][0].split('/', 1)[1]: item for item in gc}

official = {}
n_mismatch = 0
for p in h['path']:
    if p not in gc_by_path:
        continue
    ours = jd[p]['heads'][0]['bbox_norm']
    theirs = gc_by_path[p]['head'][0]
    if sum(abs(a - b) for a, b in zip(ours, theirs)) > 0.01:
        n_mismatch += 1
        continue
    official[p] = gc_by_path[p]['appearance']

json.dump(official, open(OUT, 'w'), indent=1)
print(f"matched {len(official)}/{len(h)} test images to official prompts "
      f"({n_mismatch} bbox mismatches excluded)")
print(f"saved {OUT}")
print("\nsample:")
for p in list(official)[:5]:
    print(f"  {p}: {official[p]}")
