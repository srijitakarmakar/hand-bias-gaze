"""Table S13: rebuild supp_table1_annotated_box.csv from the model outputs (the original CSV was
computed inline). Uses reanalysis_v6.py's own functions (cell-centre points, inbox, exact McNemar, BH); the only change is the hand box:
the annotated handObj box from annotations/Bounding_boxes_out_v2.csv instead of the detected box (gwi_shift_v4/shifts.csv).

Columns as in the original CSV: all / held / empty = share of the 52 / 26 / 26 originals with the point in the box; repaste, erased;
p, lost, gained = exact McNemar re-pasted vs erased; q = BH over the 8 released gaze models (as in the paper; the no-hand retrain row has no q).
Run from the repository root:  python paper/supp/tabS13_annotated_box/code/make_annotated_box_csv.py [OUT.csv]"""
import os, sys, numpy as np, pandas as pd
ROOT = '.'; os.chdir(ROOT); sys.path.insert(0, ROOT)
out = sys.argv[1] if len(sys.argv) > 1 else 'results_v6/analysis/final/supp_table1_annotated_box.csv'
sys.argv = ['reanalysis_v6.py', 'none']          # import the module without running any of its sections
import reanalysis_v6 as R

bb = pd.read_csv('annotations/Bounding_boxes_out_v2.csv').set_index('ImageFile')
R.HBOX = pd.DataFrame({'hand_x1': bb.handObj_TopLeftX, 'hand_y1': bb.handObj_TopLeftY,
                       'hand_x2': bb.handObj_TopLeftX + bb.handObj_Width, 'hand_y2': bb.handObj_TopLeftY + bb.handObj_Height}).loc[R.IMGS]
rows = []
for tag, name in R.GAZE:
    p = R.pts(tag, 'erasure_hm')
    f = {c: np.array([R.inbox(p.loc[(c, n)], R.hb(n)) for n in R.IMGS]) for c in ('original', 'repaste', 'erased')}
    pv, lost, gained = R.mcnemar(f['repaste'], f['erased'])
    rows.append(dict(model=name, all=f['original'].mean(), held=f['original'][R.HELD].mean(), empty=f['original'][~R.HELD].mean(),
                     repaste=f['repaste'].mean(), erased=f['erased'].mean(), p=pv, lost=lost, gained=gained))
A = pd.DataFrame(rows)
rel = ~A.model.str.contains('retrain'); A.loc[rel, 'q'] = R.bh(A.loc[rel, 'p'])
A.to_csv(out, index=False); print(A.round(4).to_string(index=False)); print('box share of image (mean):',
      round(float(((R.HBOX.hand_x2 - R.HBOX.hand_x1) * (R.HBOX.hand_y2 - R.HBOX.hand_y1) / (R.W * R.H)).mean()), 4))
