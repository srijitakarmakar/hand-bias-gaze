"""Table S11: pull of each item by its angle from the line of sight (the original gain_by_angle.csv
was computed inline, and its 'All' row was not saved). Reproduces every cell of the paper's table, including the 'All' row.

Placements: rounds 1-2 and horizontal gradient (objects/per_position.csv, already de-duplicated by analyze_objects_v6.py), excluding the
original spot, where the hand AND every item (plain apple, scrambled apple, mug, phone, plant, square noise) stay off the target and head.
Angle: between head-centre -> hand-box-centre and head-centre -> target-box-centre (annotations/Bounding_boxes_out_v2.csv).
Value: gain in the point measure (point in the item's box minus the same in the empty image), averaged over the 8 released gaze models
and the placements in the bin, in percentage points.
Usage: python make_gain_by_angle.py [per_position.csv(.gz)] [Bounding_boxes_out_v2.csv] [OUT.csv]"""
import os, sys, numpy as np, pandas as pd
here = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(here, '..', 'data')
pp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(D, 'per_position.csv.gz')
bbf = sys.argv[2] if len(sys.argv) > 2 else os.path.join(D, 'Bounding_boxes_out_v2.csv')
out = sys.argv[3] if len(sys.argv) > 3 else None
GM = ['Gaze-LLE', 'ViTGaze', 'GazeAnywhere', 'Chong', 'Sharingan', 'PAGE ViT-S', 'PAGE ViT-H+', 'PAGE ViT-B']
IT = ['hand', 'apple', 'apple_scrambled', 'mug', 'phone', 'plant', 'noise_square']
key = ['set', 'src_cond', 'image']


def gain_by_angle():
    d = pd.read_csv(pp); bb = pd.read_csv(bbf).set_index('ImageFile')
    d = d[d.model.isin(GM) & d.item.isin(IT) & (d.group != 'original spot')]
    ok = d.groupby(key).apply(lambda g: g.item.nunique() == len(IT) and (g.on_target.fillna(0) == 0).all() and (g.on_head.fillna(0) == 0).all())
    d = d.set_index(key).loc[ok[ok].index].reset_index()
    h = d[d.item == 'hand'].drop_duplicates(key)
    b = bb.loc[h.image]; hc = np.c_[b.HeadGaze_TopLeftX + b.HeadGaze_Width / 2, b.HeadGaze_TopLeftY + b.HeadGaze_Height / 2]
    tc = np.c_[b.GazedObj_TopLeftX + b.GazedObj_Width / 2, b.GazedObj_TopLeftY + b.GazedObj_Height / 2]
    u = np.c_[(h.x1 + h.x2) / 2, (h.y1 + h.y2) / 2] - hc; v = tc - hc
    h = h.assign(ang=np.degrees(np.arccos(np.clip((u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1), -1, 1))))
    h['abin'] = pd.cut(h.ang, [0, 10, 20, 40, 180], labels=['<10', '10-20', '20-40', '>40'], include_lowest=True)
    m = d.merge(h[key + ['abin']], on=key).groupby(key + ['abin', 'item'], observed=True).gain.mean().reset_index()   # mean over the 8 models
    t = 100 * m.pivot_table(index='abin', columns='item', values='gain', observed=True)[IT]
    t['n'] = h.groupby('abin', observed=True).size()
    a = 100 * m.groupby('item').gain.mean()[IT]; a['n'] = len(h); t.loc['All'] = a
    return t


if __name__ == '__main__':
    t = gain_by_angle()
    if out: t.to_csv(out)
    print(t.round(1).to_string())
