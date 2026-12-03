"""Rebuild the no-hand and random-removal GazeFollow training sets (Sec. 4.6, Sec. F) from the full training files.

The full files are the ones `finetune_check.ipynb` (this folder) writes for the `full` set:
  - train_preprocessed.json         (Gaze-LLE format; written by Gaze-LLE's data_prep script)
  - train_annotations_release.txt   (ViTGaze format; GazeFollow annotations with head boxes)
The lists here name the images removed from each:
  - removed_<set>_preprocessed_json.txt : 14,885 single-person images (target in or within 0.05 of a hand box)
  - removed_<set>_annotations_txt.txt   : the same removal as applied to the ViTGaze annotation file (14,956 image paths)
Rebuilding from the project's full files gives files identical to the ones used for training.

Usage: python make_splits.py <dir with the full files> <output dir>
Writes <output dir>/{nohand,randomctrl}/{train_preprocessed.json,train_annotations_release.txt}.
"""
import json, os, sys

src, out = sys.argv[1], sys.argv[2]
here = os.path.dirname(os.path.abspath(__file__))
full_json = json.load(open(os.path.join(src, 'train_preprocessed.json')))
full_txt = open(os.path.join(src, 'train_annotations_release.txt')).read().splitlines(keepends=True)

for s in ('nohand', 'randomctrl'):
    d = os.path.join(out, s); os.makedirs(d, exist_ok=True)
    rj = set(open(os.path.join(here, f'removed_{s}_preprocessed_json.txt')).read().split())
    kept = [e for e in full_json if e['path'] not in rj]
    json.dump(kept, open(os.path.join(d, 'train_preprocessed.json'), 'w'))
    rt = set(open(os.path.join(here, f'removed_{s}_annotations_txt.txt')).read().split())
    open(os.path.join(d, 'train_annotations_release.txt'), 'w').writelines(l for l in full_txt if l.split(',')[0] not in rt)
    print(f'{s}: {len(full_json) - len(kept)} images removed from the JSON ({len(kept)} kept)')
