"""Final re-analysis. One script for the main-paper numbers, on the final implementations:
  Gaze-LLE (released + retrains) and PAGE: results_v5/<set> (already official); Chong, ViTGaze (518 + DARK), Sharingan, GazeAnywhere,
  Gaze-LLE seed-2 retrains: results_v6/<set>. Targets: annotations/Bounding_boxes_out_v2.csv; target-overlap flags *_v2 files
  (recompute_target_overlap_v2.py). Writes results_v6/analysis/final/.
Usage: python reanalysis_v6.py [table1] [f3] [f4] [grad] [bgpatch] [human]   (default: all)
Definitions (paper_notes §0.2): hand box = detected hand + held-object box (gwi_shift_v4/shifts.csv, cond original); point measure =
argmax/read-out point in box; heatmap share = (hm - min) / sum inside the box (box cells floor/ceil on the grid).
Tests: point = exact McNemar (two-sided binomial on discordant images); heatmap = Wilcoxon signed-rank; BH FDR across models
within each comparison (point: 9 gaze + 2 VLM = 11; heatmap: 9 gaze). Retrains are reported separately (Finding 5), not in the FDR family."""
import os, sys, numpy as np, pandas as pd
from scipy.stats import binomtest, wilcoxon
W, H = 750, 600; OUT = 'results_v6/analysis/final'; os.makedirs(OUT, exist_ok=True)
V6 = {'chong', 'vitgaze', 'sharingan', 'gazeanywhere', 'gazelle_full_seed1', 'gazelle_nohand_seed1', 'gazelle_randomctrl_seed1'}
GAZE = [('gazelle_baseline', 'Gaze-LLE'), ('gazelle_nohand', 'Gaze-LLE (no-hand retrain)'), ('vitgaze', 'ViTGaze'), ('chong', 'Chong'),
        ('sharingan', 'Sharingan'), ('gazeanywhere', 'GazeAnywhere'), ('page_vits', 'PAGE ViT-S'), ('page_vitb', 'PAGE ViT-B'), ('page_vithplus', 'PAGE ViT-H+')]
RETRAIN = [('gazelle_full', 'Gaze-LLE full (seed 1)'), ('gazelle_randomctrl', 'Gaze-LLE random (seed 1)'), ('gazelle_nohand', 'Gaze-LLE no-hand (seed 1)'),
           ('gazelle_full_seed1', 'Gaze-LLE full (seed 2)'), ('gazelle_nohand_seed1', 'Gaze-LLE no-hand (seed 2)'), ('gazelle_randomctrl_seed1', 'Gaze-LLE random (seed 2)')]
BB = pd.read_csv('annotations/Bounding_boxes_out_v2.csv').set_index('ImageFile')
def root(tag, st): return f"results_v6/{st}" if tag in V6 else f"results_v5/{st}"
READOUT = os.environ.get('READOUT', 'centre')
# Point read-out (main paper): CELL CENTRE for every model, point = (argmax index + 0.5) / grid size.
#   Gaze-LLE, PAGE, Chong: stored points are already (i + .5)/64.   Sharingan: stored (i + 1)/64 -> -0.5/64.
#   ViTGaze: stored = DARK -> argmax cell centre of its native 296x296 map (518 px input).   GazeAnywhere: points_gazeanywhere_centre.csv
#   (native 64x64 map, gazeanywhere_native_centre.py).
# READOUT=mixed: each repo's inference rule (cell centre for Gaze-LLE/PAGE/Chong, Sharingan (i+1)/64, DARK for ViTGaze/GazeAnywhere).
# READOUT=repo: as mixed but Gaze-LLE/PAGE/Chong on the eval-code corner rule i/64.
CORNER = lambda t: t.startswith('gazelle') or t.startswith('page') or t == 'chong'
if READOUT != 'centre': OUT = f'results_v6/analysis/final_{READOUT}_readout'; os.makedirs(OUT, exist_ok=True)
def pts(tag, st):
    if READOUT == 'centre' and tag == 'gazeanywhere': return pd.read_csv(f'{root(tag, st)}/points_gazeanywhere_centre.csv').set_index(['cond', 'image'])
    p = pd.read_csv(f'{root(tag, st)}/points_{tag}.csv').set_index(['cond', 'image'])
    if READOUT == 'repo' and CORNER(tag): p[['pred_x', 'pred_y']] = p[['pred_x', 'pred_y']] - 0.5 / 64
    if READOUT == 'centre':
        if tag == 'sharingan': p[['pred_x', 'pred_y']] = p[['pred_x', 'pred_y']] - 0.5 / 64
        elif tag == 'vitgaze':
            z = hms(tag, st); xy = []
            for c, n in p.index:
                h = np.asarray(z[f'{c}/{n}'], np.float32); i, j = divmod(int(h.argmax()), h.shape[1]); xy.append(((j + .5) / h.shape[1], (i + .5) / h.shape[0]))
            p[['pred_x', 'pred_y']] = np.array(xy)
    return p
def hms(tag, st): return np.load(f'{root(tag, st)}/heatmaps_{tag}.npz')
def share(hm, b):
    hm = np.asarray(hm, np.float64); hm = hm - hm.min(); s = hm.sum(); hm = hm / s if s > 0 else hm; h, w = hm.shape; x1, y1, x2, y2 = b
    return float(hm[int(np.floor(y1 / H * h)):int(np.ceil(y2 / H * h)), int(np.floor(x1 / W * w)):int(np.ceil(x2 / W * w))].sum())
def inbox(p, b): return bool(np.isfinite(p.pred_x) and b[0] <= p.pred_x * W <= b[2] and b[1] <= p.pred_y * H <= b[3])
def mcnemar(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool); l, g = int((a & ~b).sum()), int((~a & b).sum())
    return (binomtest(l, l + g).pvalue if l + g else 1.0), l, g
def wil(a, b):
    a, b = np.asarray(a), np.asarray(b); d = b - a
    return (wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0), int((d < 0).sum()), int((d > 0).sum())
def bh(p):   # Benjamini-Hochberg adjusted p (q)
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1); return out
SH = pd.read_csv('gwi_shift_v4/shifts.csv'); HBOX = SH[SH.cond == 'original'].set_index('image')[['hand_x1', 'hand_y1', 'hand_x2', 'hand_y2']]
IMGS = sorted(HBOX.index); HELD = np.array(['image1' in n for n in IMGS])
def hb(n): return tuple(HBOX.loc[n])
WHAT = sys.argv[1:] or ['table1', 'f3', 'f4', 'grad', 'bgpatch', 'human']

# ------------------------------------------------------------------ Table 1 (A + B)
def vlm_flags(rater='claude'):
    """free-text 'names hand or held object'; Claude ratings (sentence prompt). rater='user' -> results_v6/vlm_rating (after rating)."""
    out = {}
    for m, nm, f in (('qwen', 'Qwen3-VL', 'ratings_claude_qwen_sentence.csv'), ('internvl', 'InternVL3', 'ratings_claude_internvl.csv')):
        d = pd.read_csv(f'results_v5/vlm_erasure/{f}'); d = d[d['style'] == 'sentence'] if 'style' in d else d
        out[nm] = {c: g.set_index('image').hand.astype(bool).to_dict() for c, g in d.groupby('cond')}
    if rater == 'user':
        r = pd.read_csv('results_v6/vlm_rating/BLIND_RATING_SHEET_rated.csv'); k = pd.read_csv('results_v6/vlm_rating/KEY_do_not_open_before_rating.csv')
        r = r.merge(k[['item', 'model', 'cond', 'image']], on='item'); col = [c for c in r.columns if c.startswith('on_hand')][0]
        for m, nm in (('qwen', 'Qwen3-VL'), ('internvl', 'InternVL3')):
            for c in ('original', 'erased'): out[nm][c] = r[(r.model == m) & (r.cond == c)].set_index('image')[col].astype(int).astype(bool).to_dict()
            rp = pd.read_csv('results_v6/vlm_rating/repaste_user_flags.csv')   # re-pasted answers, rated blind in the same combined sheet (split)
            out[nm]['repaste'] = rp[rp.model == m].set_index('image').user_on_hand.astype(bool).to_dict()
    return out
def table1(rater='claude', models=GAZE, tagname='table1'):
    P, Hm = [], []
    for t, nm in models:
        p = pts(t, 'erasure_hm'); z = hms(t, 'erasure_hm')
        f = {c: np.array([inbox(p.loc[(c, n)], hb(n)) for n in IMGS]) for c in ('original', 'repaste', 'erased')}
        s = {c: np.array([share(z[f'{c}/{n}'], hb(n)) for n in IMGS]) for c in ('original', 'repaste', 'erased')}
        P.append((nm, f)); Hm.append((nm, s))
    if models is GAZE:
        for nm, fl in vlm_flags(rater).items(): P.append((nm + ' (free text)', {c: np.array([fl[c][n] for n in IMGS]) for c in fl}))
    rows = []
    for nm, f in P:
        r = dict(model=nm, all=f['original'].mean(), held=f['original'][HELD].mean(), empty=f['original'][~HELD].mean())
        r['repaste'] = f['repaste'].mean() if 'repaste' in f else np.nan; r['erased'] = f['erased'].mean()
        if 'repaste' in f: r['p_rep_er'], r['lost_rep_er'], r['gained_rep_er'] = mcnemar(f['repaste'], f['erased'])
        r['p_orig_er'], r['lost_orig_er'], r['gained_orig_er'] = mcnemar(f['original'], f['erased'])
        r['empty_orig'], r['empty_er'] = f['original'][~HELD].mean(), f['erased'][~HELD].mean()
        r['p_empty_orig_er'], r['lost_empty'], r['gained_empty'] = mcnemar(f['original'][~HELD], f['erased'][~HELD])
        if 'repaste' in f: r['empty_rep'] = f['repaste'][~HELD].mean(); r['p_empty_rep_er'] = mcnemar(f['repaste'][~HELD], f['erased'][~HELD])[0]
        rows.append(r)
    A = pd.DataFrame(rows)
    for c in ('p_rep_er', 'p_orig_er', 'p_empty_orig_er', 'p_empty_rep_er'):   # FDR family = released models (+ VLMs); retrains excluded
        m = A[c].notna() & ~A.model.str.contains('retrain|seed'); A.loc[m, 'q' + c[1:]] = bh(A.loc[m, c].values)
    rows = []
    for nm, s in Hm:
        r = dict(model=nm, all=s['original'].mean(), held=s['original'][HELD].mean(), empty=s['original'][~HELD].mean(), repaste=s['repaste'].mean(), erased=s['erased'].mean())
        r['p_rep_er'], r['down_rep_er'], r['up_rep_er'] = wil(s['repaste'], s['erased']); r['p_orig_er'] = wil(s['original'], s['erased'])[0]
        r['empty_rep'], r['empty_er'] = s['repaste'][~HELD].mean(), s['erased'][~HELD].mean(); r['p_empty_rep_er'] = wil(s['repaste'][~HELD], s['erased'][~HELD])[0]
        rows.append(r)
    B = pd.DataFrame(rows)
    for c in ('p_rep_er', 'p_orig_er', 'p_empty_rep_er'):   # FDR family = released gaze models; retrains excluded
        m = ~B.model.str.contains('retrain|seed'); B.loc[m, 'q' + c[1:]] = bh(B.loc[m, c].values)
    chance = np.mean([(hb(n)[2] - hb(n)[0]) * (hb(n)[3] - hb(n)[1]) / (W * H) for n in IMGS])
    A.to_csv(f'{OUT}/{tagname}_point.csv', index=False); B.to_csv(f'{OUT}/{tagname}_heatmap.csv', index=False)
    print(f'--- {tagname} point (q over {len(A)} models)'); print(A[['model', 'all', 'held', 'empty', 'repaste', 'erased', 'q_rep_er', 'q_orig_er', 'empty_rep', 'empty_er', 'q_empty_rep_er']].round(3).to_string(index=False))
    print(f'--- {tagname} heatmap share (chance = mean box share {chance:.3f})'); print(B[['model', 'all', 'held', 'empty', 'repaste', 'erased', 'q_rep_er', 'empty_rep', 'empty_er', 'q_empty_rep_er']].round(3).to_string(index=False))
    return A, B
if 'table1' in WHAT:
    table1()
    table1(models=RETRAIN, tagname='table1_retrain')   # Finding 5 rows (own FDR family)
    if os.path.exists('results_v6/vlm_rating/BLIND_RATING_SHEET_rated.csv'): table1('user', tagname='table1_userVLM')

# ------------------------------------------------------------------ Finding 3 (round 2 moves) and Finding 4 (hand vs objects)
def boot(df, col, n=2000, seed=0):
    g = df.groupby('scene')[col].agg(['sum', 'count']); i = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    return np.percentile(g['sum'].values[i].sum(1) / g['count'].values[i].sum(1), [2.5, 97.5])
def r2_positions():
    s = pd.read_csv('gwi_shift_r2/shifts.csv'); s = s[s.cond.str.startswith('manual')].copy(); T = 5
    dh, db = s.head_change, s.body_change
    s['person'] = np.select([(dh >= -T) & (db >= -T) & ((dh > T) | (db > T)), (dh <= T) & (db <= T) & ((dh < -T) | (db < -T)),
                             (dh.abs() <= T) & (db.abs() <= T)], ['farther', 'closer', 'none'], 'mixed')
    ov = pd.read_csv('gwi_shift_r2/target_overlap_v2.csv')[['cond', 'image', 'on_target', 'on_head']]
    s = s.merge(ov, on=['cond', 'image'], how='left'); s['held'] = s.image.str.contains('image1'); return s
F3SETS = [('far_held', lambda s: s[(s.person == 'farther') & s.held]), ('far_empty', lambda s: s[(s.person == 'farther') & ~s.held]),
          ('closer', lambda s: s[s.person == 'closer'])]
if 'f3' in WHAT:
    s = r2_positions(); excl = (s.on_target > 0) | (s.on_head > 0)
    print(f'--- F3: round 2, {len(s)} moves; excluded on target (v2) {int((s.on_target > 0).sum())}, on head {int((s.on_head > 0).sum())}')
    s = s[~excl]; rows = []
    for t, nm in GAZE + RETRAIN[:2] + RETRAIN[3:]:
        p = pts(t, 'r2')
        for gname, sel in F3SETS:
            d = sel(s).copy(); b = list(zip(d.hand_x1, d.hand_y1, d.hand_x2, d.hand_y2))
            d['before'] = [inbox(p.loc[('repaste_unit', n)], bx) for n, bx in zip(d.image, b)]; d['after'] = [inbox(p.loc[(c, n)], bx) for c, n, bx in zip(d.cond, d.image, b)]
            pv, l, g = mcnemar(d.before, d.after); d['gain'] = d.after.astype(float) - d.before
            lo, hi = boot(d, 'gain'); rows.append(dict(model=nm, set=gname, n=len(d), before=d.before.mean(), after=d.after.mean(), gain=d.gain.mean(), lo=lo, hi=hi, p=pv))
    F3 = pd.DataFrame(rows)
    for gname in F3.set.unique():
        m = (F3.set == gname) & F3.model.isin([n for _, n in GAZE if 'retrain' not in n]); F3.loc[m, 'q'] = bh(F3.loc[m, 'p'].values)
    F3.to_csv(f'{OUT}/finding3_round2.csv', index=False)
    print(F3.pivot(index='model', columns='set', values='after').round(2).join(F3.pivot(index='model', columns='set', values='before').round(2), rsuffix='_before').to_string())
    print('n per set:', F3.groupby('set').n.first().to_dict(), '| q (gaze models) max per set:', F3.groupby('set').q.max().round(4).to_dict())

OBJSETS = [('apple', 'apple'), ('matched apple', 'apple_matched'), ('gray apple', 'apple_gray'), ('scrambled apple', 'apple_scrambled')]
if 'f4' in WHAT:
    s = r2_positions(); s = s[(s.person == 'farther') & (s.on_target == 0) & (s.on_head == 0)]
    ap = pd.read_csv('gwi_apple_ctrl/positions_v2.csv'); ap = ap[ap.cond.str.startswith('r2_')].copy(); ap['src'] = ap.cond.str[3:]
    s = s.merge(ap[['image', 'src', 'obj_x1', 'obj_y1', 'obj_x2', 'obj_y2', 'on_target', 'on_head']].rename(columns={'src': 'cond', 'on_target': 'a_t', 'on_head': 'a_h'}), on=['image', 'cond'])
    s = s[(s.a_t == 0) & (s.a_h == 0)]; print(f'--- F4: {len(s)} round-2 farther positions (hand and apple off target/head, v2 targets)')
    rows = []
    for t, nm in GAZE + RETRAIN[:2] + RETRAIN[3:]:
        p = pts(t, 'r2'); r = dict(model=nm, n=len(s))
        hb_ = list(zip(s.hand_x1, s.hand_y1, s.hand_x2, s.hand_y2))
        bef = np.array([inbox(p.loc[('repaste_unit', n)], b) for n, b in zip(s.image, hb_)]); aft = np.array([inbox(p.loc[(c, n)], b) for c, n, b in zip(s.cond, s.image, hb_)])
        r.update(hand_before=bef.mean(), hand_after=aft.mean())
        ob = list(zip(s.obj_x1, s.obj_y1, s.obj_x2, s.obj_y2))
        for oname, st in OBJSETS:
            q = pts(t, st); b2 = np.array([inbox(q.loc[('g_dx+0000', n)], b) for n, b in zip(s.image, ob)]); a2 = np.array([inbox(q.loc[('r2_' + c, n)], b) for c, n, b in zip(s.cond, s.image, ob)])
            r.update({f'{oname}_before': b2.mean(), f'{oname}_after': a2.mean()})
        rows.append(r)
    F4 = pd.DataFrame(rows); F4.to_csv(f'{OUT}/finding4_before_after.csv', index=False)
    show = F4[['model']].copy()
    for o in ['hand'] + [o for o, _ in OBJSETS]: show[o] = [f'{100 * b:.0f}→{100 * a:.0f}%' for b, a in zip(F4[f'{o}_before'], F4[f'{o}_after'])]
    print(show.to_string(index=False))

# ------------------------------------------------------------------ gradients (Fig 4a held/empty, Fig 4b objects); heatmap share gap
if 'grad' in WHAT:
    pos = pd.read_csv('gwi_gradient_h/positions_v2.csv'); orig_med = pos[pos.dx == 0].head_dist.median()
    hp = pos[(pos.dx != 0) & (pos.on_target == 0) & (pos.on_head == 0)].copy(); hp['grp'] = np.where(hp.image.str.contains('image1'), 'held', 'empty')
    hp['bin'] = pd.cut(hp.head_dist, np.arange(100, 751, 50)); print(f'--- gradient: {len(hp)} hand positions (median original head distance {orig_med:.0f} px)')
    rows = []; per = []
    for t, nm in GAZE + RETRAIN:
        z = hms(t, 'grad_h')
        for r in hp.itertuples():
            b = (r.hand_x1, r.hand_y1, r.hand_x2, r.hand_y2); a, bb_ = share(z[f'{r.cond}/{r.image}'], b), share(z[f'dx+0000/{r.image}'], b)
            per.append(dict(model=nm, image=r.image, scene=r.scene, grp=r.grp, bin=r.bin, dist=r.head_dist, after=a, before=bb_, diff=a - bb_))
    D = pd.DataFrame(per); D.to_csv(f'{OUT}/gradient_hand_per_position.csv', index=False)
    for (nm, grp), d in D.groupby(['model', 'grp']):
        for iv, s in d.groupby('bin', observed=True):
            if len(s) < 10 or s.scene.nunique() < 5: continue
            lo, hi = boot(s, 'diff'); rows.append(dict(model=nm, grp=grp, dist=iv.mid, gap=s['diff'].mean(), lo=lo, hi=hi, before=s.before.mean(), after=s.after.mean(), n=len(s), scenes=s.scene.nunique()))
    pd.DataFrame(rows).to_csv(f'{OUT}/gradient_hand.csv', index=False)
    ap = pd.read_csv('gwi_apple_ctrl/positions_v2.csv'); ap = ap[ap.cond.str.startswith('g_')].copy(); ap['cond'] = ap.cond.str[2:]
    M = pos.merge(ap[['image', 'cond', 'obj_x1', 'obj_y1', 'obj_x2', 'obj_y2', 'on_target', 'on_head']].rename(columns={'on_target': 'a_t', 'on_head': 'a_h'}), on=['image', 'cond'])
    M = M[(M.dx != 0) & (M.on_target == 0) & (M.on_head == 0) & (M.a_t == 0) & (M.a_h == 0)].copy(); M['bin'] = pd.cut(M.head_dist, np.arange(100, 751, 50))
    print(f'    object gradient: {len(M)} positions (hand and apple off target/head)')
    rows = []
    for t, nm in GAZE + RETRAIN:
        for o, st in [('hand', 'grad_h')] + OBJSETS:
            z = hms(t, st); pre = '' if o == 'hand' else 'g_'; cols = ('hand_x1', 'hand_y1', 'hand_x2', 'hand_y2') if o == 'hand' else ('obj_x1', 'obj_y1', 'obj_x2', 'obj_y2')
            d = pd.DataFrame([(r.scene, r.bin, share(z[f'{pre}{r.cond}/{r.image}'], [getattr(r, k) for k in cols]) - share(z[f'{pre}dx+0000/{r.image}'], [getattr(r, k) for k in cols]))
                              for r in M.itertuples()], columns=['scene', 'bin', 'diff'])
            for iv, s in d.groupby('bin', observed=True):
                if len(s) < 15 or s.scene.nunique() < 5: continue
                lo, hi = boot(s, 'diff'); rows.append(dict(model=nm, obj=o, dist=iv.mid, gap=s['diff'].mean(), lo=lo, hi=hi, n=len(s), scenes=s.scene.nunique()))
    pd.DataFrame(rows).to_csv(f'{OUT}/gradient_objects.csv', index=False); print('    written gradient_hand.csv, gradient_objects.csv')

# ------------------------------------------------------------------ background-patch control (minus placements now near the v2 target)
if 'bgpatch' in WHAT:
    import cv2
    from PIL import Image
    PL = ['p1', 'p2', 'p3']; keep = {}; dropped = []
    for n in IMGS:
        o = np.asarray(Image.open(f'gwi_bgpatch/original/{n}'), int); b = BB.loc[n]
        t = (b.GazedObj_TopLeftX, b.GazedObj_TopLeftY, b.GazedObj_TopLeftX + b.GazedObj_Width, b.GazedObj_TopLeftY + b.GazedObj_Height)
        for p in PL:
            m = (np.abs(np.asarray(Image.open(f'gwi_bgpatch/{p}/{n}'), int) - o).sum(2) > 0).astype(np.uint8)
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))) > 0   # 25 px no-go margin, as make_bgpatch_ctrl.py
            near = m[max(0, int(np.floor(t[1]))):int(np.ceil(t[3])) + 1, max(0, int(np.floor(t[0]))):int(np.ceil(t[2])) + 1].any()
            keep[(n, p)] = not near
            if near: dropped.append(f'{n} {p}')
    print(f'--- bgpatch: dropped {len(dropped)} placements within 25 px of the v2 target: {dropped}')
    rows = []
    for t, nm in GAZE + RETRAIN:
        p = pts(t, 'bgpatch'); z = hms(t, 'bgpatch'); po, pp, ho, hpch, flips = [], [], [], [], 0
        for n in IMGS:
            ks = [q for q in PL if keep[(n, q)]]
            if not ks: continue
            po.append(float(inbox(p.loc[('original', n)], hb(n)))); pp.append(np.mean([inbox(p.loc[(q, n)], hb(n)) for q in ks]))
            ho.append(share(z[f'original/{n}'], hb(n))); hpch.append(np.mean([share(z[f'{q}/{n}'], hb(n)) for q in ks]))
            flips += sum(inbox(p.loc[(q, n)], hb(n)) != inbox(p.loc[('original', n)], hb(n)) for q in ks)
        po, pp, ho, hpch = map(np.array, (po, pp, ho, hpch))
        rows.append(dict(model=nm, images=len(po), placements=sum(keep.values()), point_orig=po.mean(), point_patched=pp.mean(), flips=flips,
                         p_point=wil(po, pp)[0], hm_orig=ho.mean(), hm_patched=hpch.mean(), hm_change_pp=100 * (hpch - ho).mean(), p_hm=wil(ho, hpch)[0]))
    Bg = pd.DataFrame(rows); g = Bg.model.isin([n for _, n in GAZE if 'retrain' not in n])
    for c in ('p_point', 'p_hm'): Bg.loc[g, 'q' + c[1:]] = bh(Bg.loc[g, c].values)
    Bg.to_csv(f'{OUT}/bgpatch.csv', index=False); print(Bg[['model', 'placements', 'point_orig', 'point_patched', 'flips', 'q_point', 'hm_change_pp', 'q_hm']].round(4).to_string(index=False))

# ------------------------------------------------------------------ human on-target rates (gaze-judgement clicks), v1 vs v2 target boxes
if 'human' in WHAT:
    h = pd.read_csv('human_clicks_lab.csv'); h = h[h.task == 'gaze judgement']
    OLD = pd.read_csv('annotations/Bounding_boxes_out.csv').set_index('ImageFile')
    def on(bb, r): b = bb.loc[r.image]; return b.GazedObj_TopLeftX <= r.x <= b.GazedObj_TopLeftX + b.GazedObj_Width and b.GazedObj_TopLeftY <= r.y <= b.GazedObj_TopLeftY + b.GazedObj_Height
    h['on_v1'] = [on(OLD, r) for r in h.itertuples()]; h['on_v2'] = [on(BB, r) for r in h.itertuples()]
    s = h.groupby('scene')[['on_v1', 'on_v2']].mean(); h.to_csv(f'{OUT}/human_on_target.csv', index=False)
    print(f'--- human gaze-judgement clicks on the target: v1 {h.on_v1.mean():.3f} -> v2 {h.on_v2.mean():.3f} (n = {len(h)}); held {h[h.condition=="present"].on_v2.mean():.3f}, empty {h[h.condition=="absent"].on_v2.mean():.3f}')
    print(s.loc[['scene1', 'scene6']].round(2).to_string()); print('scenes with < 50% on target (v2):', s[s.on_v2 < .5].round(2).to_dict()['on_v2'])

# ------------------------------------------------------------------ why the pull grows with distance: angle / contrast / saliency regression
if 'angreg' in WHAT:
    D = pd.read_csv(f'{OUT}/gradient_hand_per_position.csv'); pos = pd.read_csv('gwi_gradient_h/positions_v2.csv')
    sal = pd.read_csv('results_v5/salience/salience.csv'); sal = sal[(sal.object == 'hand') & (sal.set == 'grad')].rename(columns={'src_cond': 'cond'})
    pos = pos.merge(sal[['image', 'cond', 'sal_rel', 'dE_ring']], on=['image', 'cond'], how='left')
    def ang(r):
        b = BB.loc[r.image]; hc = np.array([b.HeadGaze_TopLeftX + b.HeadGaze_Width / 2, b.HeadGaze_TopLeftY + b.HeadGaze_Height / 2])
        tc = np.array([b.GazedObj_TopLeftX + b.GazedObj_Width / 2, b.GazedObj_TopLeftY + b.GazedObj_Height / 2])
        u, v = np.array([r.hand_cx, (r.hand_y1 + r.hand_y2) / 2]) - hc, tc - hc
        return np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))
    pos['angle'] = [ang(r) for r in pos.itertuples()]
    D = D.merge(pos[['image', 'head_dist', 'angle', 'sal_rel', 'dE_ring', 'hand_x1', 'cond']].assign(dist=lambda d: d.head_dist), on=['image', 'dist'], how='left').dropna(subset=['angle', 'sal_rel', 'dE_ring'])
    cols = ['dist', 'angle', 'dE_ring', 'sal_rel']; sd = {c: D.drop_duplicates(['image', 'cond'])[c].std() for c in cols}
    print(f'--- angle regression on {D.drop_duplicates(["image", "cond"]).shape[0]} gradient positions; SDs: ' + ', '.join(f'{c} {sd[c]:.1f}' for c in cols))
    rows = []; rng = np.random.default_rng(0)
    for nm, d in D.groupby('model', sort=False):
        X = np.c_[np.ones(len(d)), [(d[c] - d[c].mean()) / sd[c] for c in cols]].astype(float) if False else np.c_[np.ones(len(d)), np.column_stack([(d[c] - d[c].mean()) / sd[c] for c in cols])]
        y = d['diff'].values; beta = np.linalg.lstsq(X, y, rcond=None)[0]; sc = d.scene.values; us = np.unique(sc); idx = {k: np.where(sc == k)[0] for k in us}
        bs = np.array([np.linalg.lstsq(X[ii], y[ii], rcond=None)[0] for ii in (np.concatenate([idx[k] for k in rng.choice(us, len(us))]) for _ in range(1000))])
        for j, c in enumerate(['intercept'] + cols):
            lo, hi = np.percentile(bs[:, j], [2.5, 97.5]); rows.append(dict(model=nm, term=c, coef_pp=100 * beta[j], lo=100 * lo, hi=100 * hi, sig=bool(lo > 0 or hi < 0)))
    R = pd.DataFrame(rows); R.to_csv(f'{OUT}/gradient_angle_regression.csv', index=False)
    print(R[R.term != 'intercept'].assign(cell=lambda r: r.coef_pp.round(1).astype(str) + np.where(r.sig, '*', '')).pivot(index='model', columns='term', values='cell').to_string())

# ------------------------------------------------------------------ relative bias (hand vs target) per prediction
# rel = (d_target - d_hand) / (d_target + d_hand); d_hand = distance to the hand-box centre, d_target = distance to the GazedObj-box centre
# (corrected targets); +1 = on the hand, -1 = on the target, 0 = equidistant. Also % of points in the target box. 52 images per condition.
if 'relbias' in WHAT:
    def tbox(n): b = BB.loc[n]; return (b.GazedObj_TopLeftX, b.GazedObj_TopLeftY, b.GazedObj_TopLeftX + b.GazedObj_Width, b.GazedObj_TopLeftY + b.GazedObj_Height)
    def ctr(b): return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    rows = []
    for t, nm in GAZE + RETRAIN[:2] + RETRAIN[3:]:
        p = pts(t, 'erasure_hm'); r = dict(model=nm)
        for c in ('original', 'repaste', 'erased'):
            v, ont = [], []
            for n in IMGS:
                q = p.loc[(c, n)]; x = np.array([q.pred_x * W, q.pred_y * H]); dh, dt = np.linalg.norm(x - ctr(hb(n))), np.linalg.norm(x - ctr(tbox(n)))
                v.append((dt - dh) / (dt + dh)); ont.append(inbox(q, tbox(n)))
            v = np.array(v); r[f'rel_{c}'] = v.mean(); r[f'rel_{c}_held'] = v[HELD].mean(); r[f'rel_{c}_empty'] = v[~HELD].mean(); r[f'on_target_{c}'] = np.mean(ont)
            if c == 'original': vo = v
            if c == 'repaste': vr = v
        r['p_rel_rep_er'] = wil(vr, v)[0]; r['rel_frac_closer_hand_orig'] = (vo > 0).mean(); rows.append(r)
    Rb = pd.DataFrame(rows); g = Rb.model.isin([n for _, n in GAZE if 'retrain' not in n]); Rb.loc[g, 'q_rel_rep_er'] = bh(Rb.loc[g, 'p_rel_rep_er'].values)
    Rb.to_csv(f'{OUT}/relative_bias.csv', index=False)
    print(Rb[['model', 'rel_original', 'rel_original_held', 'rel_original_empty', 'rel_frac_closer_hand_orig', 'on_target_original', 'rel_repaste', 'rel_erased', 'on_target_repaste', 'on_target_erased', 'q_rel_rep_er']].round(3).to_string(index=False))
