"""
Figure 1 of the paper: the research workflow diagram (vector SVG/PDF plus 300 dpi PNG).

Usage: run from analysis/:  python make_workflow_figure.py
Writes figures/fig_workflow.svg, .pdf and .png.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BLUE, GREY = '#2c6fbb', '#6b7280'
LIGHT, BAND, DARK = '#eef4fb', '#f3f4f6', '#1f2937'
plt.rcParams.update({'svg.fonttype': 'path', 'pdf.fonttype': 42, 'font.size': 9})

W, H = 7.2, 6.04
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis('off')
fig.canvas.draw()
R = fig.canvas.get_renderer()
PAD = 0.08
TEXTS = []          # (text artist, left, right) for the fit check


def text(x, y, s, box_l, box_r, **kw):
    t = ax.text(x, y, s, **kw)
    TEXTS.append((t, box_l, box_r))
    return t


BW, GAP = 2.10, 0.35
XS = [0.10, 0.10 + BW + GAP, 0.10 + 2 * (BW + GAP)]
BH, HEAD = 1.92, 0.34
ROW_Y = [4.02, 1.55]                      # bottom edge of each row of stage boxes

STAGES = [
    ('1', 'Data collection', ['National SME survey', '(SurveyMonkey)', '5,314 responses',
                              '143 raw columns', '36 states and the FCT'], 'Section 3.2'),
    ('2', 'Data preparation', ['Identifiers removed', 'Missing values coded by type',
                               '546 blank-AI firms excluded', 'Primary sample: n = 4,768',
                               '9 TOE-mapped features', '(10 encoded columns)'], 'Sections 3.3 and 3.5'),
    ('3', 'Readiness label', ['Four sub-scores: tool adoption,', 'AI awareness, perceived benefit,',
                              'self-assessed capability', 'Formative composite (0 to 4)',
                              'Median split: High vs Low', 'Validity: VIF, anchors'], 'Section 3.4'),
    ('4', 'Model development', ['Split 60/20/20: train,', 'validation and test', 'k-NN, RF, ET, LightGBM,',
                                'HGB, SVM-RBF (4 families)', '+ stacking ensemble', 'Tuned on validation set'],
     'Sections 3.6 and 3.7'),
    ('5', 'Inferential comparison', ['Retrained, tested once', '2,000-replicate bootstrap',
                                     '95% confidence intervals', 'DeLong tests (top four)',
                                     '5-fold CV stability'], 'Section 3.7'),
    ('6', 'Explainability', ['SHAP for LightGBM:', 'global, dependence, cases', 'Permutation importance',
                             'in four model families', 'Rank agreement of', 'importance orderings'], 'Section 3.8'),
]

centres = []
for k, (num, title, lines, sec) in enumerate(STAGES):
    x0 = XS[k % 3]
    y0 = ROW_Y[k // 3]
    ax.add_patch(FancyBboxPatch((x0, y0), BW, BH, boxstyle='round,pad=0,rounding_size=0.06',
                                fc=LIGHT, ec=BLUE, lw=1.1, zorder=1))
    ax.add_patch(FancyBboxPatch((x0, y0 + BH - HEAD), BW, HEAD, boxstyle='round,pad=0,rounding_size=0.06',
                                fc=BLUE, ec=BLUE, lw=1.1, zorder=2))
    ax.add_patch(plt.Rectangle((x0, y0 + BH - HEAD), BW, HEAD / 2, fc=BLUE, ec='none', zorder=2))
    text(x0 + PAD, y0 + BH - HEAD / 2, '%s   %s' % (num, title), x0, x0 + BW, color='white',
         fontsize=9.5, fontweight='bold', va='center', ha='left', zorder=3)
    ty = y0 + BH - HEAD - 0.17
    for ln in lines:
        text(x0 + PAD, ty, ln, x0, x0 + BW, color=DARK, fontsize=8.6, va='center', ha='left', zorder=3)
        ty -= 0.205
    text(x0 + BW - PAD, y0 + 0.09, sec, x0, x0 + BW, color=GREY, fontsize=7.4, style='italic',
         va='bottom', ha='right', zorder=3)
    centres.append((x0, y0))


def arrow(pts, **kw):
    for (xa, ya), (xb, yb) in zip(pts[:-2], pts[1:-1]):
        ax.plot([xa, xb], [ya, yb], color=GREY, lw=1.3, solid_capstyle='butt', zorder=0)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>', mutation_scale=11, color=GREY, lw=1.3,
                                 shrinkA=0, shrinkB=0, zorder=0))


mid = lambda r: ROW_Y[r] + (BH - HEAD) / 2
for r in (0, 1):
    for c in (0, 1):
        arrow([(XS[c] + BW + 0.03, mid(r)), (XS[c + 1] - 0.03, mid(r))])
# stage 3 -> stage 4: down, back across, down
yj = (ROW_Y[0] + ROW_Y[1] + BH) / 2
arrow([(XS[2] + BW / 2, ROW_Y[0] - 0.03), (XS[2] + BW / 2, yj), (XS[0] + BW / 2, yj),
       (XS[0] + BW / 2, ROW_Y[1] + BH + 0.03)])

# band: analyses built on the pipeline
BY, BHH = 0.10, 1.00
ax.add_patch(FancyBboxPatch((0.10, BY), W - 0.20, BHH, boxstyle='round,pad=0,rounding_size=0.06',
                            fc=BAND, ec=GREY, lw=1.0, zorder=1))
text(0.10 + PAD, BY + BHH - 0.17, 'Analyses built on the pipeline (Sections 3.9 and 4.4 to 4.10)', 0.10,
     W - 0.10, color=DARK, fontsize=9.2, fontweight='bold', va='center', ha='left', zorder=3)
ITEMS = [('Central analysis:', 'nested ablation (4.4)'),
         ('Common-method variance', 'assessment (4.6)'),
         ('Robustness and', 'sensitivity (4.9)'),
         ('Fairness by founder', 'gender (4.10)')]
iw, ig = (W - 0.20 - 2 * PAD - 3 * 0.10) / 4, 0.10
for i, (a, b) in enumerate(ITEMS):
    x0 = 0.10 + PAD + i * (iw + ig)
    core = i == 0                            # the ablation is the paper's central analysis (Section 3.1)
    ax.add_patch(FancyBboxPatch((x0, BY + 0.10), iw, 0.54, boxstyle='round,pad=0,rounding_size=0.04',
                                fc=LIGHT if core else 'white', ec=BLUE if core else GREY, lw=1.4 if core else 0.8,
                                zorder=2))
    for yy, s_ in ((0.37, a), (0.16, b)):
        text(x0 + 0.06, BY + 0.10 + yy, s_, x0, x0 + iw, color=DARK, fontsize=8.0, va='center', ha='left',
             fontweight='bold' if core else 'normal', zorder=3)
yb = ROW_Y[1] - 0.14                       # bracket joining the three bottom-row stages
for c in range(3):
    ax.plot([XS[c] + BW / 2] * 2, [ROW_Y[1] - 0.03, yb], color=GREY, lw=1.3, zorder=0)
ax.plot([XS[0] + BW / 2, XS[2] + BW / 2], [yb, yb], color=GREY, lw=1.3, solid_capstyle='butt', zorder=0)
arrow([(W / 2, yb), (W / 2, BY + BHH + 0.03)])

# every label must sit inside its box with at least 0.04 in to spare on the right
fig.canvas.draw()
inv = ax.transData.inverted()
for t, l, r in TEXTS:
    bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
    (x1, _), (x2, _) = inv.transform((bb.x0, 0)), inv.transform((bb.x1, 0))
    assert x1 >= l + 0.03 and x2 <= r - 0.04, ('does not fit', t.get_text(), round(x2 - r, 3))

import re
import sys
from pathlib import Path

OUTDIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'figures'
STEM = sys.argv[2] if len(sys.argv) > 2 else 'fig_workflow'
OUTDIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTDIR / (STEM + '.pdf'), facecolor='white', metadata={'CreationDate': None})
fig.savefig(OUTDIR / (STEM + '.png'), dpi=300, facecolor='white')
fig.savefig(OUTDIR / (STEM + '.svg'), facecolor='white', metadata={'Date': None})
svg = (OUTDIR / (STEM + '.svg')).read_text(encoding='utf8')
svg = re.sub(r'<!DOCTYPE[^>]*>\s*', '', svg)                 # no external DTD reference
svg = re.sub(r'\s*<metadata>.*?</metadata>', '', svg, flags=re.S)
(OUTDIR / (STEM + '.svg')).write_text(svg, encoding='utf8')
print('written; aspect', W / H)
