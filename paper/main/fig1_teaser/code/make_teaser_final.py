"""FINAL teaser (copy of make_teaser.py with final numbers; writes results_v6/analysis/figures_final/fig1_teaser.*).
Figure 1 (teaser), v2. Left: GWI scene18image2_no with Gaze-LLE (baseline) heatmap + predicted point and the 25 human
clicks: (a) original, (b) hand erased (gwi_erasure_v3), (c) hand moved +400 px (gwi_gradient_h). Photos cropped at the top (shelf) to
save space. Right (d): for each of the ten models, % of the 52 GWI photographs with the prediction on the hand (detected hand box) in the
original (blue) and after the hand is erased (grey), sorted by the original value; humans (% of 1,300 clicks; originals only) and
chance (mean hand-box share of the image). Gaze models: point measure; Gaze-LLE/PAGE from results_v5 (unchanged), Chong/ViTGaze/
Sharingan/GazeAnywhere from the official-preprocessing runs (results_v6). VLMs: one-sentence free-text answers naming the hand or held
object. Original vs re-pasted control differ by <= 4 points for every model (fig1_dumbbell_values.csv), so original -> erased is shown.
Writes results_v6/analysis/teaser/fig1_teaser.{pdf,png}."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from PIL import Image
os.chdir('.'); OUT = 'results_v6/analysis/figures_final'; os.makedirs(OUT, exist_ok=True)
W, H = 750, 600; N = 'scene18image2_no.png'; DX = 'dx+0400'; CROP_Y0 = 95   # crop the top (shelf); head and table stay
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.linewidth': .6, 'pdf.fonttype': 42})
INK, INK2, MUTED, BLUE, GREY, RED, AQUA = '#0b0b0b', '#52514e', '#8a8984', '#2a78d6', '#a3a29c', '#e34948', '#1baf7a'

bb = pd.read_csv('annotations/Bounding_boxes_out_v2.csv').set_index('ImageFile').loc[N]
tgt = (bb.GazedObj_TopLeftX, bb.GazedObj_TopLeftY, bb.GazedObj_Width, bb.GazedObj_Height)
pe = pd.read_csv('results_v5/erasure_hm/points_gazelle_baseline.csv').set_index(['cond', 'image']); he = np.load('results_v5/erasure_hm/heatmaps_gazelle_baseline.npz')
pg = pd.read_csv('results_v5/grad_h/points_gazelle_baseline.csv').set_index(['cond', 'image']); hg = np.load('results_v5/grad_h/heatmaps_gazelle_baseline.npz')
hc = pd.read_csv('human_clicks_lab.csv'); hc = hc[(hc.task == 'gaze judgement') & (hc.image == N)]

blk = pd.read_csv('gwi_shift_v4/shifts.csv'); blk = blk[blk.cond == 'original'].set_index('image'); imgs = sorted(blk.index)
def rate(f, c):
    p = pd.read_csv(f); p = p[p.cond == c].set_index('image').reindex(imgs); b = blk.loc[imgs, ['hand_x1', 'hand_y1', 'hand_x2', 'hand_y2']].values
    x, y = p.pred_x.values * W, p.pred_y.values * H; return 100 * ((x >= b[:, 0]) & (x <= b[:, 2]) & (y >= b[:, 1]) & (y <= b[:, 3])).mean()
# FINAL: panel (d) from reanalysis_v6.py's final table (official implementations, cell-centre point for every
# gaze model; VLM rows = the user's blind ratings of the one-sentence answers, kappa vs Claude 0.97).
T1 = pd.read_csv('results_v6/analysis/final/table1_userVLM_point.csv').set_index('model')
NM = {'Gaze-LLE': 'Gaze-LLE', 'ViTGaze': 'ViTGaze', 'Chong': 'Chong', 'GazeAnywhere': 'GazeAnywhere', 'Sharingan': 'Sharingan', 'PAGE ViT-S': 'PAGE ViT-S',
      'PAGE ViT-H+': 'PAGE ViT-H+', 'PAGE ViT-B': 'PAGE ViT-B', 'Qwen3-VL': 'Qwen3-VL (free text)', 'InternVL3': 'InternVL3 (free text)'}
V = {k: (100 * T1.loc[v, 'all'], 100 * T1.loc[v, 'erased']) for k, v in NM.items()}
HUM = 100 * 41 / 5850   # pooled lab (3/1,300) + online (38/4,550)
CH = 100 * np.mean([(blk.loc[n, 'hand_x2'] - blk.loc[n, 'hand_x1']) * (blk.loc[n, 'hand_y2'] - blk.loc[n, 'hand_y1']) / (W * H) for n in imgs])

FW, FH = 6.875, 1.40
fig = plt.figure(figsize=(FW, FH)); IW = 1.38; IH = IW * (H - CROP_Y0) / W; IB = 0.21
TY = (IB + IH + 0.05) / FH
def ax_in(x, y, w, h): return fig.add_axes([x / FW, y / FH, w / FW, h / FH])
panels = [('(a) Original', 'gwi_erasure_v3/original', pe, he, 'original', True), ('(b) Hand erased', 'gwi_erasure_v3/erased', pe, he, 'erased', False),
          ('(c) Hand moved', f'gwi_gradient_h/{DX}', pg, hg, DX, False)]
for j, (title, folder, P, Hz, c, hum) in enumerate(panels):
    x0 = 0.02 + j * (IW + 0.045); ax = ax_in(x0, IB, IW, IH)
    ax.imshow(np.array(Image.open(f'{folder}/{N}').convert('RGB').resize((W, H))))
    hm = np.asarray(Hz[f'{c}/{N}'], np.float32); hm = (hm - hm.min()) / (np.ptp(hm) + 1e-9)
    hm = np.array(Image.fromarray(hm).resize((W // 2, H // 2), Image.BICUBIC)).clip(0, 1)
    rgba = plt.get_cmap('inferno')(hm); rgba[..., 3] = 0.75 * np.clip((hm - 0.08) / 0.6, 0, 1) ** 0.8
    ax.imshow(rgba, extent=(0, W, H, 0))
    ax.add_patch(Rectangle(tgt[:2], *tgt[2:], fill=False, ec='white', lw=.8, ls=(0, (3, 2))))
    if hum: ax.scatter(hc.x, hc.y, s=5, c=AQUA, edgecolors='white', linewidths=.3, zorder=5)
    px, py = P.loc[(c, N), ['pred_x', 'pred_y']]; ax.plot(px * W, py * H, 'o', ms=5, color=RED, mec='white', mew=.8, zorder=6)
    ax.set_xlim(0, W); ax.set_ylim(H, CROP_Y0); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    fig.text(x0 / FW, TY, title, fontsize=7.5, color=INK, va='bottom')
# legend markers drawn as in the images: coloured dot with a white ring; a thin dark outer ring makes the white ring visible on the white page
from matplotlib.legend_handler import HandlerTuple
def ringed(col, ms, mew): return (Line2D([], [], marker='o', ls='', ms=ms + 2 * mew + .35, color='#c9c8c3', mec='none'),
                                  Line2D([], [], marker='o', ls='', ms=ms, color=col, mec='white', mew=mew))
leg = [ringed(RED, 4.6, 1.2), ringed(AQUA, 3.2, .9), Patch(facecolor='none', edgecolor=INK2, ls=(0, (3, 2)), lw=.9)]
fig.legend(leg, ['Model prediction', 'Human judgments', 'Ground-truth target'], handler_map={tuple: HandlerTuple(ndivide=1)}, loc='lower left', bbox_to_anchor=(0.02 / FW, 0.0), ncol=3, frameon=False, fontsize=6.3, handletextpad=.5, columnspacing=1.4, borderaxespad=0.1)

# (d) original -> hand erased, one sorted list (VLMs not set apart)
DX0 = 0.02 + 3 * (IW + 0.045) + 0.05
fig.text(DX0 / FW, TY, '(d) Erroneous prediction on the hand', fontsize=7.5, color=INK, va='bottom')
ax = ax_in(DX0 + 0.70, 0.25, FW - DX0 - 0.70 - 0.10, IB + IH - 0.25)
rows = [('Humans', (HUM, None))] + sorted(V.items(), key=lambda t: t[1][0])
for i, (name, (o, e)) in enumerate(rows):
    if e is not None:
        ax.plot([e, o], [i, i], color='#d4d3ce', lw=1.6, solid_capstyle='round', zorder=1)
        ax.plot(e, i, 'o', ms=3.6, color=GREY, mec='white', mew=.5, zorder=2)
    ax.plot(o, i, 'o', ms=4.2 if name == 'Humans' else 3.8, color=AQUA if name == 'Humans' else BLUE, mec='white', mew=.5, zorder=3)
ax.axvline(CH, color=MUTED, lw=.6, ls=(0, (3, 2)), zorder=0)
ax.text(CH + 1, len(rows) - .35, 'chance', fontsize=5.3, color=MUTED, va='bottom')
ax.text(rows[-1][1][0] + 2.5, len(rows) - 1, f'{rows[-1][1][0]:.0f}%', fontsize=5.5, color=INK2, va='center')   # top row value only
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=5.7, color=INK); ax.set_ylim(-.6, len(rows) - .1)
ax.set_xlim(0, 70); ax.set_xticks([0, 20, 40, 60]); ax.set_xticklabels(['0', '20', '40', '60'], fontsize=5.8, color=INK2)
ax.set_xlabel('Prediction in hand box (% of photos)', fontsize=5.8, color=INK2, labelpad=1)
ax.tick_params(length=0, pad=1.5); ax.grid(axis='x', color='#e6e5e0', lw=.5); ax.set_axisbelow(True)
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color('#bdbcb6')
# human-model gap: straight arrow along the (otherwise empty) Humans row, from 0.2% to the most affected model
top = rows[-1][1][0]
ax.annotate('', xy=(top, 0), xytext=(HUM + 1.0, 0), arrowprops=dict(arrowstyle='<->', color=RED, lw=.9, shrinkA=0, shrinkB=0), zorder=5)
ax.text((HUM + top) / 2 + 6, 0.42, f'gap: {top:.0f}% vs {HUM:.1f}%', color=RED, fontsize=5.8, fontweight='bold', ha='center', va='bottom')
ax.get_yticklabels()[0].set_color(AQUA); ax.get_yticklabels()[0].set_fontweight('bold')
ax.legend(handles=[Line2D([], [], marker='o', ls='', ms=4, color=BLUE, mec='white', label='original'),
                   Line2D([], [], marker='o', ls='', ms=4, color=GREY, mec='white', label='hand erased')],
          loc='lower right', bbox_to_anchor=(1.0, 0.17), frameon=False, fontsize=5.6, handletextpad=.2, borderaxespad=.1, labelspacing=.3)
for ext in ('pdf', 'png'): fig.savefig(f'{OUT}/fig1_teaser.{ext}', dpi=300)
pd.DataFrame([(k, o, e) for k, (o, e) in rows], columns=['row', 'original_pct', 'erased_pct']).assign(chance=CH).to_csv(f'{OUT}/fig1_bar_values.csv', index=False)
print('saved; rows', [(k, round(o, 1), None if e is None else round(e, 1)) for k, (o, e) in rows], 'chance', round(CH, 1))
