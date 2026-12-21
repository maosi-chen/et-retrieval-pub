# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Architecture schematic of the transformer (publication figure, print size).

Output: figures_pub/FS_architecture.pdf/.png and its caption (captions_arch.md).
Content follows the configuration in data/config/model_config.json and
model_baseline_TRFM_ResMLP_LF_CGF_LMM_TDL.py (d_model 96, 2 encoder layers,
2 cross-attention layers, 1-block prediction head; loss = adaptive robust + TDL).
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import pubstyle as ps

ps.use()

C_IN = '#f1f0ec'       # inputs
C_STA = '#dbe8f8'      # static branch (light blue)
C_DYN = '#fde3d3'      # dynamic branch (light orange)
C_FUS = '#e4e0f4'      # fusion / head (light purple)
C_LOSS = '#ffffff'
EDGE = '#6f6d68'


def box(ax, x, y, w, h, text, fc, fs=6.5, bold=False, ls='-'):
  p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.012', fc=fc, ec=EDGE, lw=0.7,
                     ls=ls, mutation_aspect=1)
  ax.add_patch(p)
  ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=ps.INK,
          fontweight='bold' if bold else 'normal', linespacing=1.15)
  return (x, y, w, h)


def arrow(ax, p0, p1, ls='-', color=EDGE, rad=0.0, text=None, tx=0, ty=0, ha='center'):
  a = FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=6, lw=0.8, color=color, ls=ls,
                      connectionstyle=f'arc3,rad={rad}', shrinkA=1, shrinkB=1)
  ax.add_patch(a)
  if text:
    ax.text((p0[0] + p1[0]) / 2 + tx, (p0[1] + p1[1]) / 2 + ty, text, fontsize=5.8, color=ps.INK2, ha=ha,
            va='center', style='italic')


def mid_top(b):
  return (b[0] + b[2] / 2, b[1] + b[3])


def mid_bot(b):
  return (b[0] + b[2] / 2, b[1])


def mid_right(b):
  return (b[0] + b[2], b[1] + b[3] / 2)


def mid_left(b):
  return (b[0], b[1] + b[3] / 2)


fig = plt.figure(figsize=(ps.FULL_W, 4.9))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')

# ---------------- inputs (row at the bottom) ----------------
y_in, h_in = 0.035, 0.115
b_land = box(ax, 0.010, y_in, 0.150, h_in, 'Landsat observation\n(overpass day)\n6 bands, surface temp.,\nEVI, NDTI, NIRv', C_IN)
b_site = box(ax, 0.170, y_in, 0.130, h_in, 'Soil properties\n(9 x 6 depths)\nlocation, elevation,\nclimate normals', C_IN)
b_ae = box(ax, 0.310, y_in, 0.105, h_in, 'AlphaEarth\nembedding\n(64)', C_IN)
b_sen = box(ax, 0.425, y_in, 0.075, h_in, 'Landsat\nsensor\n(5, 7, 8)', C_IN)
b_wx = box(ax, 0.560, y_in, 0.235, h_in, 'Daily weather and soil moisture\n(14 variables) + day of year\n32 days: overpass day and\n31 preceding days', C_IN)

# ---------------- static branch ----------------
b_aep = box(ax, 0.310, 0.215, 0.105, 0.060, 'Latent\nprojection', C_STA)
b_emb = box(ax, 0.425, 0.215, 0.075, 0.060, 'Embedding\n(max-norm)', C_STA)
b_gate = box(ax, 0.060, 0.215, 0.200, 0.060, 'Context gate: feature-wise\nscaling from AlphaEarth', C_STA)
b_senc = box(ax, 0.060, 0.330, 0.440, 0.065, 'Static encoder: residual dense block -> context vector (d = 96)', C_STA)
b_rep = box(ax, 0.060, 0.450, 0.440, 0.055, 'Context repeated over the 32 days + positional encoding (queries)', C_STA)

arrow(ax, mid_top(b_land), (b_gate[0] + 0.05, b_gate[1]))
arrow(ax, mid_top(b_site), (b_gate[0] + 0.17, b_gate[1]))
arrow(ax, mid_top(b_ae), mid_bot(b_aep))
arrow(ax, mid_left(b_aep), mid_right(b_gate))
ax.text((b_gate[0] + b_gate[2] + b_aep[0]) / 2, b_gate[1] + b_gate[3] / 2 + 0.006, 'gate', fontsize=5.8,
        color=ps.INK2, style='italic', ha='center', va='bottom')
arrow(ax, mid_top(b_sen), mid_bot(b_emb))
arrow(ax, mid_top(b_gate), (b_gate[0] + b_gate[2] / 2, b_senc[1]))
arrow(ax, mid_top(b_aep), (b_aep[0] + b_aep[2] / 2, b_senc[1]))
arrow(ax, mid_top(b_emb), (b_emb[0] + b_emb[2] / 2, b_senc[1]))
arrow(ax, mid_top(b_senc), mid_bot(b_rep))

# ---------------- dynamic branch ----------------
b_proj = box(ax, 0.560, 0.215, 0.235, 0.060, 'Linear projection (d = 96)\n+ positional encoding', C_DYN)
b_enc = box(ax, 0.560, 0.325, 0.235, 0.075, 'Transformer encoder x 2\n(pre-norm, 4 heads,\ngated feed-forward)', C_DYN)
arrow(ax, mid_top(b_wx), mid_bot(b_proj))
arrow(ax, mid_top(b_proj), mid_bot(b_enc))

# ---------------- fusion ----------------
b_xatt = box(ax, 0.180, 0.565, 0.615, 0.075,
             'Cross-attention fusion x 2: queries = static context, keys/values = encoded weather sequence\n'
             '(triangular mask: each day attends to itself and earlier days)', C_FUS)
arrow(ax, mid_top(b_rep), (b_rep[0] + b_rep[2] / 2, b_xatt[1]), text='Q', tx=0.012)
arrow(ax, mid_top(b_enc), (b_enc[0] + b_enc[2] / 2, b_xatt[1]), text='K, V', tx=0.022)

b_mix = box(ax, 0.180, 0.690, 0.270, 0.060, 'Latent manifold mixup\n(training only)', '#ffffff', ls='--')
b_head = box(ax, 0.480, 0.690, 0.315, 0.060, 'Prediction head: residual dense block\n+ skip connection of daily weather', C_FUS)
arrow(ax, (b_xatt[0] + 0.12, b_xatt[1] + b_xatt[3]), mid_bot(b_mix), ls='--')
arrow(ax, mid_right(b_mix), mid_left(b_head), ls='--')
arrow(ax, (b_head[0] + b_head[2] / 2, b_xatt[1] + b_xatt[3]), mid_bot(b_head))
# weather skip connection from the input box to the head, in its own lane on the right
xl = 0.835
y0 = b_wx[1] + b_wx[3] / 2
y1 = b_head[1] + b_head[3] / 2
ax.plot([b_wx[0] + b_wx[2], xl, xl], [y0, y0, y1], color=EDGE, lw=0.8, solid_capstyle='butt')
arrow(ax, (xl, y1), mid_right(b_head))
ax.text(xl + 0.008, (y0 + y1) / 2, 'skip connection\n(daily weather)', fontsize=5.8, color=ps.INK2,
        style='italic', ha='left', va='center')

# ---------------- outputs and losses ----------------
b_seq = box(ax, 0.480, 0.800, 0.315, 0.055, 'Predicted ET sequence (32 days)', C_FUS)
b_d0 = box(ax, 0.180, 0.800, 0.270, 0.055, 'ET on the overpass day\n(first element)', C_FUS, bold=True)
arrow(ax, mid_top(b_head), mid_bot(b_seq))
arrow(ax, mid_left(b_seq), mid_right(b_d0))
b_l1 = box(ax, 0.180, 0.905, 0.270, 0.065, 'Adaptive robust loss\nvs observed overpass-day ET', C_LOSS)
b_l2 = box(ax, 0.480, 0.905, 0.315, 0.065, 'Temporal derivative loss (weight 20)\nvs observed day-to-day ET changes', C_LOSS)
arrow(ax, mid_top(b_d0), mid_bot(b_l1))
arrow(ax, mid_top(b_seq), mid_bot(b_l2))

# branch labels
ax.text(0.060, 0.525, 'Static branch', fontsize=7, color=ps.INK, fontweight='bold', ha='left', va='center')
ax.text(0.560, 0.420, 'Dynamic branch', fontsize=7, color=ps.INK, fontweight='bold', ha='left', va='center')
ax.text(0.010, 0.170, 'Inputs', fontsize=7, color=ps.INK, fontweight='bold', ha='left', va='center')
ax.text(0.180, 0.985, 'Training objective', fontsize=7, color=ps.INK, fontweight='bold', ha='left', va='center')

ps.save(fig, 'FS_architecture')
ps.add_caption('FS_architecture', '''
Architecture of the transformer model. Static site descriptors (bottom left) and the 32-day sequence of daily weather, soil
moisture, and day-of-year variables (bottom right) are processed in two branches. In the static branch, a latent projection
of the AlphaEarth embedding generates a feature-wise gate that scales the physical static inputs (overpass-day Landsat
observation, soil properties, location and climate); the gated inputs, the latent embedding, and a learned embedding of the
Landsat sensor are encoded into a context vector (width 96). In the dynamic branch, the daily inputs are projected to width 96,
combined with positional encodings, and passed through two pre-normalized transformer encoder layers. Two cross-attention
layers fuse both branches, with the static context repeated over the 32 days and combined with the same positional encodings as queries and the encoded weather sequence as
keys and values (triangular mask toward earlier days; the overpass day attends to all 32 positions). The prediction head, which also receives the daily weather inputs through
a skip connection, outputs a 32-day ET sequence whose first element is the ET estimate for the overpass day. The model is
trained with the adaptive robust loss on the overpass-day ET and a temporal derivative loss (weight 20) on the day-to-day
changes of the ET sequence; past ET observations are used only as targets of this loss, not as inputs. Latent manifold mixup
(dashed) is applied during training only. Configuration details are listed in Table S1.
''', file='captions_arch.md')
print('ok')
